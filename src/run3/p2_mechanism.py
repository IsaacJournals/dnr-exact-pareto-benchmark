"""Run 3, P2: mechanism of the random-key (E2) deficit - interventions.
Encodings (common3 docstring): E2D (tree-level duplicate filtering), E2N (non-bridge keys only,
dimension-reduced control), E2DN (both), E2M (per-gene mutation probability 1/m, as E1R), E1RD (E1R +
duplicate filtering). Baselines E1R and E2 are taken from P1 (same seeds, settings, cap).
Runs: E2D on the six bi-objective instances; E2N, E2DN, E2M, E1RD on the two primary instances 33-R0, 69-R0;
six MOEAs, run-2 tuned setting of the E2 (E1R for E1RD) variant of the same algorithm, seeds 0-29, cap x5.
Analysis per (instance, MOEA, checkpoint budget): mean fraction found, full-front runs (Wilson CI), unique
evaluations spent, yield (unique per raw look-up), gap closure G = (X - E2) / (E1R - E2) on mean fraction found
(cells with E1R - E2 >= 0.02), difference in full-front proportion vs E2 (Newcombe CI).
(For E1RD the relevant contrast is X - E1R: does duplicate filtering also help the loop encoding? reported as
frac_diff_vs_E1R; its gap closure is not interpreted.)
Decision rule (pre-declared): median G(E2D) over eligible large-budget cells >= 0.5 -> re-proposal mechanism
supported; 0.2-0.5 partly; < 0.2 not supported. Same rule reported for E2N, E2M (alternative explanations).
Usage: python p2_mechanism.py nproc [--analyse-only]"""
import os, sys
import numpy as np, pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C

def tasks():
    st = C.run2_settings(); T = []
    algs = ['NSGA2', 'MOEAD'] if C.SMOKE else C.MOEAS
    scope = os.environ.get('RUN3_P2_SCOPE', 'all')          # 'primary': E2D on 33-R0 and 69-R0 only (tier A)
    bi = ['33-R0', '69-R0'] if (C.SMOKE or scope == 'primary') else C.BI6
    for ik in bi:
        for a in algs:
            for s in C.SEEDS: T.append(('P2', ik, a, 'E2D', st[(a, 'E2')], s, 'x5'))
    for ik in ['33-R0', '69-R0']:
        for a in algs:
            for e in ['E2N', 'E2DN', 'E2M']:
                for s in C.SEEDS: T.append(('P2', ik, a, e, st[(a, 'E2')], s, 'x5'))
            for s in C.SEEDS: T.append(('P2', ik, a, 'E1RD', st[(a, 'E1R')], s, 'x5'))
    return T

def analyse(P2):
    P1 = pd.read_csv(C.RES + 'p1_raw.csv', dtype={'found_bits': str})
    D = pd.concat([P1[P1.alg.isin(C.MOEAS) & P1.enc.isin(['E1R', 'E2'])], P2], ignore_index=True)
    D['yield'] = D.n_unique_evals / D.n_raw_evals.clip(lower=1)
    A = D.groupby(['instance', 'alg', 'enc', 'budget', 'budget_level']).agg(
        n=('seed', 'count'), frac_mean=('frac_found', 'mean'), full=('frac_found', lambda x: int((x >= 1 - 1e-12).sum())),
        pop_frac_mean=('pop_frac_found', 'mean'), pop_full=('pop_frac_found', lambda x: int((x >= 1 - 1e-12).sum())),
        hv_median=('hv_ratio', 'median'), unique_median=('n_unique_evals', 'median'), raw_median=('n_raw_evals', 'median'),
        yield_median=('yield', 'median'), dup_offspring_median=('dup_offspring', 'median'), dup_failed_median=('dup_failed', 'median'),
        cap_runs=('hit_raw_cap', 'sum'), evals_full_median=('evals_to_full_front', 'median')).reset_index()
    lo, hi = zip(*[C.wilson(k, n) for k, n in zip(A.full, A.n)]); A['full_wilson_lo'] = lo; A['full_wilson_hi'] = hi
    rows = []
    for (ik, a, B), g in A.groupby(['instance', 'alg', 'budget']):
        g = g.set_index('enc')
        if 'E1R' not in g.index or 'E2' not in g.index: continue
        gap = g.loc['E1R', 'frac_mean'] - g.loc['E2', 'frac_mean']
        for e in g.index:
            if e in ('E1R', 'E2'): continue
            d, dl, dh = C.newcombe_diff(g.loc[e, 'full'], g.loc[e, 'n'], g.loc['E2', 'full'], g.loc['E2', 'n'])
            rows.append(dict(instance=ik, alg=a, budget=B, budget_level=g.loc[e, 'budget_level'], enc=e,
                             frac_E1R=g.loc['E1R', 'frac_mean'], frac_E2=g.loc['E2', 'frac_mean'], frac_X=g.loc[e, 'frac_mean'],
                             gap_E1R_minus_E2=gap, eligible=bool(gap >= 0.02),
                             gap_closure=(g.loc[e, 'frac_mean'] - g.loc['E2', 'frac_mean']) / gap if gap >= 0.02 else np.nan,
                             frac_diff_vs_E1R=g.loc[e, 'frac_mean'] - g.loc['E1R', 'frac_mean'],
                             full_diff_vs_E2=d, full_diff_lo=dl, full_diff_hi=dh))
    G = pd.DataFrame(rows)
    dec = []
    for e, g in G[G.budget_level == 'large'].groupby('enc'):
        el = g[g.eligible]; m = el.gap_closure.median() if len(el) else np.nan
        verdict = 'n/a' if np.isnan(m) else ('supported' if m >= 0.5 else ('partly' if m >= 0.2 else 'not supported'))
        dec.append(dict(enc=e, n_cells=len(g), n_eligible=len(el), median_gap_closure=m,
                        median_gap_closure_without_MOEAD=el[el.alg != 'MOEAD'].gap_closure.median() if len(el) else np.nan,
                        verdict=verdict))
    return A, G, pd.DataFrame(dec)

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    T = tasks()
    P2 = C.run_tasks('P2', T, nproc); C.write_csv(P2, 'p2_raw.csv')
    A, G, Dc = analyse(P2)
    C.write_csv(A, 'p2_summary.csv'); C.write_csv(G, 'p2_gap_closure.csv'); C.write_csv(Dc, 'p2_decision.csv')
    print(Dc.to_string())
