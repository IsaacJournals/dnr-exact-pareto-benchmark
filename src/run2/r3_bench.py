"""Run 2, step 3: benchmark with unique-evaluation accounting, frozen tuned settings.
Each run (instance, alg, enc, setting, seed) is stored as soon as it finishes in
cache_run2/bench/<inst>/<alg>_<enc>_<seed>.pkl (resumable; a finished run is never recomputed
unless --force); when every run of an instance is present, the instance is assembled into
results/run2/raw_<inst>.csv and results/run2/curves_<inst>.csv.gz.
All requested instances share one process pool (longest runs first).
Usage: python r3_bench.py nproc inst1,inst2,... [--force] [--quick]"""
import os, sys, time, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C

def variants(ikey):
    """E1P (MOEAs and RS) only on the primary instances (PROTOCOL amendment A1)."""
    encs = C.ENCS if C.INSTANCES[ikey]['primary'] else ['E1R', 'E2']
    ch = pd.read_csv(C.OUT_RES + 'tuning_choice.csv')
    st = {(r.alg, r.enc): r.chosen_setting for r in ch.itertuples()}
    V = [(a, e, st[(a, e)]) for a in C.MOEAS for e in encs]
    V += [('RS', e, '-') for e in encs] + [('PLS', 'tree', '-')]
    return V

def pkl_path(t, sfx):
    ikey, a, e, st, s = t
    d = os.path.join(C.CACHE, 'bench' + sfx, ikey); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{a}_{e}_{s}.pkl')

def run_and_store(args):
    t, sfx = args
    r, c = C.one_run(t)
    p = pkl_path(t, sfx); tmp = p + '.tmp'
    with open(tmp, 'wb') as f: pickle.dump((r, c), f)
    os.replace(tmp, p)
    return t, r

def cost(t):
    ikey, a, e, st, s = t
    w = {'MOEAD': 3, 'AGEMOEA': 2}.get(a, 1) * (3 if C.INSTANCES[ikey]['feeder'] == '69' else 1)
    if a in ('RS', 'PLS'): w = 0.1
    return -w

if __name__ == '__main__':
    nproc = int(sys.argv[1]); insts = sys.argv[2].split(',')
    force = '--force' in sys.argv; quick = '--quick' in sys.argv
    seeds = C.SEEDS[:2] if quick else C.SEEDS
    sfx = '_quick' if quick else ''
    allT = {ik: [(ik, a, e, st, s) for (a, e, st) in variants(ik) for s in seeds] for ik in insts}
    todo = [t for ik in insts for t in allT[ik] if force or not os.path.exists(pkl_path(t, sfx))]
    for ik in insts: C.get_inst(ik)
    print('runs total', sum(len(v) for v in allT.values()), 'to do', len(todo), flush=True)
    todo.sort(key=lambda t: (insts.index(t[0]) // 2, cost(t), t))
    t0 = time.time()
    if todo:
        with Pool(nproc) as p:
            for i, (t, r) in enumerate(p.imap_unordered(run_and_store, [(t, sfx) for t in todo], chunksize=1)):
                if i % 20 == 0 or i == len(todo) - 1:
                    print(f'{i+1}/{len(todo)} {time.time()-t0:.0f}s last {t} hv {r[-1]["hv_ratio"]:.4f} '
                          f'uniq {r[-1]["n_unique_evals"]} raw {r[-1]["n_raw_total"]}', flush=True)
    for ik in insts:
        rows, curves = [], []
        for t in allT[ik]:
            with open(pkl_path(t, sfx), 'rb') as f: r, c = pickle.load(f)
            rows += r; curves += c
        raw = pd.DataFrame(rows).sort_values(['budget', 'alg', 'enc', 'seed'])
        raw.to_csv(C.OUT_RES + f'raw_{ik}{sfx}.csv', index=False)
        pd.DataFrame(curves).sort_values(['alg', 'enc', 'seed', 'unique_evals']).to_csv(
            C.OUT_RES + f'curves_{ik}{sfx}.csv.gz', index=False)
        print(ik, 'assembled', len(raw), 'rows', flush=True)
    print('total', round(time.time() - t0, 1), flush=True)
