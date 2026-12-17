"""Fast smoke test (about 10-20 s): re-enumerates the 33-bus feeder from scratch and checks it
against the published numbers and the shipped table results/configs_33.parquet.
Writes nothing. Usage (from the repository root): python src/smoke_test.py [nproc]"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = 1000
_D = {}

def _work(opens):
    if '33' not in _D: _D['33'] = core.load_feeder('33')
    return core.evaluate_batch(_D['33'], opens)

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    d = core.load_feeder('33')
    opens, ncand = core.enumerate_cotrees(d)
    n_mt = int(core.spanning_tree_count(d['fb'], d['tb'], d['nodes']))
    with Pool(nproc) as p:
        parts = p.map(_work, [opens[s:s + CHUNK] for s in range(0, len(opens), CHUNK)], chunksize=4)
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    conv = out['conv']; i = np.argmin(np.where(conv, out['loss_kw'], np.inf))
    min_loss = float(out['loss_kw'][i]); min_open = sorted(int(b) + 1 for b in opens[i])
    checks = {
        'candidate 5-subsets = 376,992': int(ncand) == 376992,
        'radial configurations = 50,751': len(opens) == 50751,
        'matrix-tree count = 50,751': n_mt == 50751,
        'PF non-converged = 6,073': int((~conv).sum()) == 6073,
        'min loss = 139.55 kW': abs(min_loss - 139.5513472203863) < 1e-6,
        'min-loss open set = {7, 9, 14, 32, 37}': min_open == [7, 9, 14, 32, 37],
    }
    ref = os.path.join(ROOT, 'results', 'configs_33.parquet')
    if os.path.exists(ref):
        df = pd.read_parquet(ref)
        same_sets = np.array_equal(df[[f'open{j+1}' for j in range(5)]].to_numpy(), opens.astype(np.int64) + 1)
        m = df['conv'].to_numpy()
        checks['identical to shipped configs_33.parquet (open sets, conv, loss, ENS_R0)'] = bool(
            same_sets and np.array_equal(m, conv)
            and np.allclose(df['loss_kw'].to_numpy()[m], out['loss_kw'][m], rtol=0, atol=1e-9)
            and np.allclose(df['ENS_R0'].to_numpy()[m], out['ENS_R0'][m], rtol=0, atol=1e-6))
    print(f'33-bus: {len(opens)} radial configurations, min loss {min_loss:.4f} kW, open {min_open}, '
          f'{time.time() - t0:.1f} s')
    for k, v in checks.items(): print(('PASS ' if v else 'FAIL ') + k)
    sys.exit(0 if all(checks.values()) else 1)
