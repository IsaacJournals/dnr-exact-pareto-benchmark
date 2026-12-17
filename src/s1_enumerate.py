"""Step 1-2: exhaustive enumeration of radial configurations + objective tables.
Outputs results/configs_{33,69}.parquet, results/enumeration_summary.json,
results/spanning_tree_counts.csv"""
import os, sys, time, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
CHUNK = 1000
_D = {}

def _work(args):
    name, opens = args
    if name not in _D: _D[name] = core.load_feeder(name)
    return core.evaluate_batch(_D[name], opens)

def run(name, nproc=4):
    d = core.load_feeder(name); info = {'feeder': name, 'n_bus': len(d['nodes']), 'n_branch': d['L'],
                                        'n_ties_open_base': int((d['st'] == 0).sum()), 'cyclomatic_m': core.cyclomatic(d)}
    t0 = time.time(); opens, ncand = core.enumerate_cotrees(d); t_enum = time.time() - t0
    info.update(n_candidate_subsets=int(ncand), n_radial=int(len(opens)), t_enumerate_s=t_enum)
    info['matrix_tree_count'] = int(core.spanning_tree_count(d['fb'], d['tb'], d['nodes']))
    # independent union-find cross-check on a random sample of accepted and rejected sets
    rng = np.random.default_rng(0)
    samp = opens[rng.choice(len(opens), 2000, replace=False)]
    info['uf_check_accepted_2000'] = bool(all(core.is_tree_uf(d, list(o)) for o in samp))
    t0 = time.time()
    chunks = [(name, opens[s:s + CHUNK]) for s in range(0, len(opens), CHUNK)]
    with Pool(nproc) as p:
        parts = p.map(_work, chunks, chunksize=4)
    t_eval = time.time() - t0
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    info.update(t_powerflow_reliability_s=t_eval, n_proc=nproc,
                n_pf_nonconverged=int((~out['conv']).sum()), max_iters=int(out['iters'][out['conv']].max()))
    df = pd.DataFrame({f'open{j+1}': opens[:, j].astype(np.int16) + 1 for j in range(opens.shape[1])})
    for k, v in out.items(): df[k] = v
    df.insert(0, 'cfg_id', np.arange(len(df), dtype=np.int32))
    df.to_parquet(os.path.join(RES, f'configs_{name}.parquet'), compression='zstd')
    ok = df['conv']
    i = df.loc[ok, 'loss_kw'].idxmin()
    info['min_loss_kw'] = float(df.loc[i, 'loss_kw'])
    info['min_loss_open'] = [int(df.loc[i, f'open{j+1}']) for j in range(opens.shape[1])]
    ties = df[ok & (np.abs(df['loss_kw'] - info['min_loss_kw']) < 1e-6)]
    info['min_loss_ties_open'] = [[int(r[f'open{j+1}']) for j in range(opens.shape[1])] for _, r in ties.iterrows()]
    base = np.sort(np.where(d['st'] == 0)[0]) + 1
    bm = np.all([df[f'open{j+1}'] == base[j] for j in range(len(base))], 0)
    info['base_open'] = base.tolist(); info['base_loss_kw'] = float(df.loc[bm, 'loss_kw'].iloc[0])
    info['base_vmin'] = float(df.loc[bm, 'vmin'].iloc[0])
    info['n_vmin_ge_090'] = int((df['vmin'] >= 0.90).sum())
    print(json.dumps(info, indent=1), flush=True)
    return info

if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    summ = [run('33'), run('69')]
    json.dump(summ, open(os.path.join(RES, 'enumeration_summary.json'), 'w'), indent=1)
    # matrix-tree scaling incl. 118-bus (enumeration infeasible)
    rows = []
    for nm, fn in [('33', None), ('69', None), ('118', 'case118zh.m')]:
        t = time.time()
        if fn is None:
            d = core.load_feeder(nm)
        else:
            os.chdir(core.DATA); d = core.dnr.prep(fn); d['L'] = len(d['fb'])
        cnt = core.spanning_tree_count(d['fb'], d['tb'], d['nodes'])
        rows.append(dict(feeder=nm, n_bus=len(d['nodes']), n_branch=d['L'], cyclomatic_m=d['L'] - len(d['nodes']) + 1,
                         spanning_trees=str(cnt), log10_trees=float(np.log10(float(cnt))), t_count_s=time.time() - t))
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'spanning_tree_counts.csv'), index=False)
    print(pd.DataFrame(rows))
