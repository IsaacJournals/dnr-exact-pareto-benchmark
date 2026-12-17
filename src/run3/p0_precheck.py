"""Run 3, P0: pre-checks computed only from saved run-2 files (no optimisation run).
(a) Coverage of the exact front by the union of ALL run-2 runs (found_bits), per instance x budget, and by
    the union of each single variant's 30 runs. If the union of all runs contains every exact vector, a
    pooled union-of-all-runs reference equals the exact front for that cell (the P1 comparison is then
    trivially identical for that reference type; P1 adds low budgets and subset-study references).
(b) Run-2 CPU seconds per (feeder, alg, enc) run, used by estimate_cost.py.
Outputs: p0_run2_union_coverage.csv, p0_run2_variant_union_coverage.csv, p0_run2_cpu_per_run.csv"""
import numpy as np, pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C

R = []
for ik in C.ALL7:
    R.append(pd.read_csv(C.RUN2 + f'raw_{ik}.csv', dtype={'found_bits': str}))
R = pd.concat(R, ignore_index=True); R['variant'] = R.alg + '-' + R.enc

def union_bits(bits):
    a = np.array([[c == '1' for c in b] for b in bits]); return a.any(0)

rows, vrows = [], []
for (ik, B), g in R.groupby(['instance', 'budget']):
    u = union_bits(g.found_bits); n = len(u)
    rows.append(dict(instance=ik, budget=B, budget_level=g.budget_level.iloc[0], n_runs=len(g), n_exact_vectors=n,
                     n_found_by_union_all_runs=int(u.sum()), union_contains_full_front=bool(u.all()),
                     n_variants_whose_union_has_full_front=int(sum(union_bits(h.found_bits).all() for _, h in g.groupby('variant'))),
                     n_variants=g.variant.nunique()))
    for v, h in g.groupby('variant'):
        uv = union_bits(h.found_bits)
        vrows.append(dict(instance=ik, budget=B, variant=v, n_found_by_union_30_runs=int(uv.sum()), n_exact_vectors=n,
                          union_full=bool(uv.all()), missing_vec_ids='|'.join(str(i) for i in np.where(~uv)[0])))
C.write_csv(pd.DataFrame(rows), 'p0_run2_union_coverage.csv')
C.write_csv(pd.DataFrame(vrows), 'p0_run2_variant_union_coverage.csv')
L = R[R.budget_level == 'large']
cpu = L.groupby(['feeder', 'alg', 'enc']).agg(cpu_s_mean=('cpu_s_full_run', 'mean'), raw_median=('n_raw_total', 'median'),
                                              unique_median=('n_unique_total', 'median'), cap_share=('hit_raw_cap', 'mean'),
                                              n=('seed', 'count')).reset_index()
cpu['cpu_ms_per_raw'] = 1000 * cpu.cpu_s_mean / cpu.raw_median
C.write_csv(cpu, 'p0_run2_cpu_per_run.csv')
print(pd.DataFrame(rows).to_string())
print('run-2 total CPU h (large-budget rows = one per run):', round(L.cpu_s_full_run.sum() / 3600, 2))
