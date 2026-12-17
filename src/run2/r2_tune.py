"""Run 2, step 2: equal light tuning of every MOEA on the tuning instance 33-R0 with seeds 100-104
(disjoint from the benchmark seeds 0-29). Grid: common2.GRID / grid_for(). Selection per
algorithm x encoding: highest mean archive HV ratio at 2,000 unique evaluations; ties -> mean HV ratio
at 10,000, then mean fraction found at 10,000, then grid order. Writes
results/run2/tuning_raw.csv, tuning_summary.csv, tuning_choice.csv.
Usage: python r2_tune.py [nproc] [--only=ALG1,ALG2]"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C

TUNE_INST = '33-R0'

def tasks():
    T = []
    for alg in C.MOEAS:
        for enc in C.ENCS:
            for st in C.grid_for(alg):
                for seed in C.TUNE_SEEDS:
                    T.append((TUNE_INST, alg, enc, st, seed))
    return T

def choose(raw):
    s = raw.pivot_table(index=['alg', 'enc', 'setting', 'seed'], columns='budget', values=['hv_ratio', 'frac_found']).reset_index()
    s.columns = ['alg', 'enc', 'setting', 'seed', 'ff_2000', 'ff_10000', 'hv_2000', 'hv_10000']
    summ = s.groupby(['alg', 'enc', 'setting']).agg(hv_2000_mean=('hv_2000', 'mean'), hv_2000_median=('hv_2000', 'median'),
                                                   hv_10000_mean=('hv_10000', 'mean'), ff_10000_mean=('ff_10000', 'mean'),
                                                   n_seeds=('seed', 'count')).reset_index()
    order = {st: i for i, st in enumerate(['S1', 'S2', 'S3', 'S2T10', 'S3T10'])}
    summ['grid_order'] = summ['setting'].map(order)
    ch = []
    for (alg, enc), g in summ.groupby(['alg', 'enc']):
        g = g.copy()
        g['r'] = list(zip(-g.hv_2000_mean.round(12), -g.hv_10000_mean.round(12), -g.ff_10000_mean.round(12), g.grid_order))
        best = g.sort_values('r').iloc[0]
        ch.append(dict(alg=alg, enc=enc, chosen_setting=best.setting, hv_2000_mean=best.hv_2000_mean,
                       hv_10000_mean=best.hv_10000_mean, ff_10000_mean=best.ff_10000_mean,
                       run1_setting_S1_hv_2000_mean=float(g[g.setting == 'S1'].hv_2000_mean.iloc[0]),
                       n_settings_tried=len(g)))
    return summ.drop(columns='grid_order'), pd.DataFrame(ch)

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    T = tasks(); C.get_inst(TUNE_INST)
    only = [a.split('=')[1] for a in sys.argv if a.startswith('--only=')]
    keep = None
    if only:   # re-run only these algorithms, keep the saved rows of the others (used after the SPEA2 fix)
        keep = pd.read_csv(C.OUT_RES + 'tuning_raw.csv', dtype={'found_bits': str})
        keep = keep[~keep.alg.isin(only[0].split(','))]
        T = [t for t in T if t[1] in only[0].split(',')]
    T.sort(key=lambda t: (t[1] != 'MOEAD', t))
    print('tuning runs', len(T), flush=True); t0 = time.time(); rows = []
    with Pool(nproc) as p:
        for i, (r, c) in enumerate(p.imap_unordered(C.one_run, T, chunksize=1)):
            rows += r
            if i % 25 == 0 or i == len(T) - 1:
                print(f'{i+1}/{len(T)} {time.time()-t0:.0f}s', flush=True)
    raw = pd.DataFrame(rows)
    if keep is not None: raw = pd.concat([keep, raw], ignore_index=True)
    raw = raw.sort_values(['alg', 'enc', 'setting', 'seed', 'budget'])
    raw.to_csv(C.OUT_RES + 'tuning_raw.csv', index=False)
    summ, ch = choose(raw)
    summ.to_csv(C.OUT_RES + 'tuning_summary.csv', index=False)
    ch.to_csv(C.OUT_RES + 'tuning_choice.csv', index=False)
    print(ch.to_string()); print('total', time.time() - t0)
