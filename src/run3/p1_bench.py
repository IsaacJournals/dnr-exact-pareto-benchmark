"""Run 3, P1 (and the base for P2, P3, P8): re-run of the complete run-2 benchmark with archive logging.
Same instances, variants, run-2 tuned settings, seeds 0-29, unique-evaluation budgets, raw cap 5 x budget.
Every run stores its unique-evaluation log, so archives, pooled references and low-budget results
(200/500/1000/2000) can be computed. Determinism gate G1: every overlapping field must equal run 2
(hv_ratio |diff| < 1e-12, n_unique_evals, n_raw_evals, found_bits, pop_hv_ratio).
SMOKE: reduced variant set, 2 seeds, tiny budgets on 33-R0, 69-R0, 69-R0-F3; plus G1 on 3 run-2 runs at full budget.
Usage: python p1_bench.py nproc  -> p1_raw.csv, gate_G1_determinism.csv"""
import os, sys, subprocess, json
import numpy as np, pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C

def tasks():
    insts = ['33-R0', '69-R0', '69-R0-F3'] if C.SMOKE else C.ALL7
    return [('P1', ik, a, e, st, s, 'x5') for ik in insts for (a, e, st) in C.smoke_filter(C.run2_variants(ik)) for s in C.SEEDS]

def gate(df):
    """compare with run-2 raw rows at the run-2 budgets."""
    out = []
    for ik, g in df.groupby('instance'):
        r2 = pd.read_csv(C.RUN2 + f'raw_{ik}.csv', dtype={'found_bits': str})
        m = g.merge(r2, on=['instance', 'alg', 'enc', 'seed', 'budget'], suffixes=('', '_r2'))
        for _, r in m.iterrows():
            ok = (abs(r.hv_ratio - r.hv_ratio_r2) < 1e-12 and r.n_unique_evals == r.n_unique_evals_r2 and
                  r.n_raw_evals == r.n_raw_evals_r2 and str(r.found_bits) == str(r.found_bits_r2) and
                  abs(r.pop_hv_ratio - r.pop_hv_ratio_r2) < 1e-12)
            out.append(dict(instance=ik, alg=r.alg, enc=r.enc, seed=r.seed, budget=r.budget, identical_to_run2=bool(ok),
                            hv_ratio=r.hv_ratio, hv_ratio_run2=r.hv_ratio_r2, n_unique=r.n_unique_evals,
                            n_unique_run2=r.n_unique_evals_r2, n_raw=r.n_raw_evals, n_raw_run2=r.n_raw_evals_r2))
    return pd.DataFrame(out)

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if '--gate-only' in sys.argv:       # called by the smoke run with RUN3_FULLBUDGET=1
        st = C.run2_settings()
        T = [('G1', '33-R0', 'NSGA2', 'E1R', st[('NSGA2', 'E1R')], 0, 'x5'),
             ('G1', '33-R0', 'NSGA2', 'E2', st[('NSGA2', 'E2')], 1, 'x5'),
             ('G1', '33-R0', 'PLS', 'tree', '-', 2, 'x5')]
        df = C.run_tasks('G1', T, nproc)
        G = gate(df); C.write_csv(G, 'gate_G1_determinism.csv')
        print(G.to_string()); print('G1 all identical:', bool(G.identical_to_run2.all()) and len(G) > 0)
        sys.exit(0)
    df = C.run_tasks('P1', tasks(), nproc)
    C.write_csv(df, 'p1_raw.csv')
    if not C.SMOKE:
        G = gate(df); C.write_csv(G, 'gate_G1_determinism.csv')
        print('G1 all identical:', bool(G.identical_to_run2.all()), 'rows', len(G))
    else:   # full-budget determinism gate in a separate process (budgets are module constants)
        env = dict(os.environ, RUN3_FULLBUDGET='1')
        subprocess.run([sys.executable, '-u', os.path.abspath(__file__), str(nproc), '--gate-only'], env=env, check=True)
    print('P1 rows', len(df))
