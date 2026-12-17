"""Run 3, P3: sensitivity to the raw look-up cap on 69-R0 and 69-R0-F3.
Cap modes: x5 (run 2; taken from P1), x20, none (no look-up cap: stop at the unique budget, or after
STALL_RAW = 2,500 consecutive look-ups without a new configuration, or at the safety ceiling 50 x budget).
All MOEA variants of the two instances (run-2 settings), seeds 0-29. RS and PLS never reach the x5 cap in run 2,
so their P1 runs are used unchanged for every cap mode (checked: hit_raw_cap = 0).
Analysis per cap mode: per-variant mean fraction found, full-front runs (Wilson), share of unique budget spent,
Friedman mean ranks of archive HV ratio and of fraction found; Kendall tau-b of the variant ranking vs x5;
per MOEA the E1R - E2 difference in full-front proportion (Newcombe CI); PLS rank.
Decision rule (pre-declared): run-2 conclusions are cap-robust if tau_b >= 0.80 for both metrics at both budgets,
the sign of E1R - E2 is unchanged for every MOEA, and MOEA/D-E2 remains the lowest MOEA by mean fraction found.
Usage: python p3_cap.py nproc"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C

def tasks():
    T = []
    for ik in (['69-R0', '69-R0-F3']):
        V = [v for v in C.smoke_filter(C.run2_variants(ik)) if v[0] in C.MOEAS]
        for cap in os.environ.get('RUN3_P3_CAPS', 'x20 none').split():     # tier A: RUN3_P3_CAPS=x20
            T += [('P3', ik, a, e, st, s, cap) for (a, e, st) in V for s in C.SEEDS]
    return T

def mean_ranks(D, metric):
    W = D.pivot_table(index='seed', columns='variant', values=metric).dropna(axis=1)
    return pd.Series(stats.rankdata(-W.to_numpy(), axis=1).mean(0), index=W.columns)

def analyse(P3):
    P1 = pd.read_csv(C.RES + 'p1_raw.csv', dtype={'found_bits': str})
    P1 = P1[P1.instance.isin(['69-R0', '69-R0-F3'])]
    base_rs = P1[~P1.alg.isin(C.MOEAS)]
    parts = [P1]
    for cap in ('x20', 'none'):
        b = base_rs.copy(); b['cap_mode'] = cap; parts.append(b)
    D = pd.concat(parts + [P3], ignore_index=True)
    D['budget_share_spent'] = D.n_unique_evals / D.budget
    S = D.groupby(['instance', 'cap_mode', 'budget', 'variant']).agg(
        n=('seed', 'count'), frac_mean=('frac_found', 'mean'), full=('frac_found', lambda x: int((x >= 1 - 1e-12).sum())),
        pop_frac_mean=('pop_frac_found', 'mean'), hv_median=('hv_ratio', 'median'), share_spent_median=('budget_share_spent', 'median'),
        runs_cap=('hit_raw_cap', 'sum'), runs_stalled=('stalled', 'sum'), raw_median=('n_raw_total', 'median'),
        cpu_s_mean=('cpu_s_full_run', 'mean')).reset_index()
    lo, hi = zip(*[C.wilson(k, n) for k, n in zip(S.full, S.n)]); S['full_wilson_lo'] = lo; S['full_wilson_hi'] = hi
    R, E = [], []
    for (ik, B), g in D.groupby(['instance', 'budget']):
        base = {m: mean_ranks(g[g.cap_mode == 'x5'], m) for m in ('hv_ratio', 'frac_found')}
        for cap in ('x20', 'none'):
            gc = g[g.cap_mode == cap]
            if gc.empty: continue
            row = dict(instance=ik, budget=B, cap_mode=cap)
            for m in ('hv_ratio', 'frac_found'):
                mr = mean_ranks(gc, m); common = base[m].index.intersection(mr.index)
                row[f'tau_b_{m}'] = stats.kendalltau(base[m][common], mr[common], variant='b').statistic if len(common) > 2 else np.nan
                row[f'pls_rank_{m}'] = mr.get('PLS-tree', np.nan); row[f'pls_rank_{m}_x5'] = base[m].get('PLS-tree', np.nan)
            sc = S[(S.instance == ik) & (S.budget == B) & (S.cap_mode == cap)]
            moea = sc[sc.variant.str.split('-').str[0].isin(C.MOEAS)]
            row['lowest_moea_variant'] = moea.sort_values('frac_mean').variant.iloc[0] if len(moea) else ''
            R.append(row)
        for cap in ('x5', 'x20', 'none'):
            sc = S[(S.instance == ik) & (S.budget == B) & (S.cap_mode == cap)].set_index('variant')
            for a in C.MOEAS:
                if f'{a}-E1R' in sc.index and f'{a}-E2' in sc.index:
                    x, y = sc.loc[f'{a}-E1R'], sc.loc[f'{a}-E2']
                    d, dl, dh = C.newcombe_diff(x.full, x.n, y.full, y.n)
                    E.append(dict(instance=ik, budget=B, cap_mode=cap, alg=a, frac_E1R=x.frac_mean, frac_E2=y.frac_mean,
                                  full_diff=d, full_diff_lo=dl, full_diff_hi=dh, sign=np.sign(x.frac_mean - y.frac_mean)))
    R = pd.DataFrame(R); E = pd.DataFrame(E)
    if len(E):
        sg = E.pivot_table(index=['instance', 'budget', 'alg'], columns='cap_mode', values='sign')
        flips = int((sg.nunique(axis=1) > 1).sum())
    else: flips = np.nan
    return S, R, E, flips

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    P3 = C.run_tasks('P3', tasks(), nproc); C.write_csv(P3, 'p3_raw.csv')
    S, R, E, flips = analyse(P3)
    C.write_csv(S, 'p3_summary.csv'); C.write_csv(R, 'p3_rank_stability.csv'); C.write_csv(E, 'p3_encoding_by_cap.csv')
    moead_lowest = bool(len(R) and (R.lowest_moea_variant == 'MOEAD-E2').all())
    robust = bool(len(R) and (R[['tau_b_hv_ratio', 'tau_b_frac_found']].min().min() >= 0.80) and flips == 0 and moead_lowest)
    pd.DataFrame([dict(n_sign_flips_E1R_vs_E2=flips, min_tau=R[['tau_b_hv_ratio', 'tau_b_frac_found']].min().min() if len(R) else np.nan,
                       moead_e2_lowest_everywhere=moead_lowest, cap_robust=robust)]).to_csv(C.RES + 'p3_decision.csv', index=False)
    print(R.to_string()); print('sign flips', flips, 'cap-robust', robust)
