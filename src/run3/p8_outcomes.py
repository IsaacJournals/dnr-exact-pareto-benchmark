"""Run 3, P8: final population AND archive outcomes, fraction found and full-front probability as primary.
Input: P1 runs (and P2/P3/P4T if present). For every instance x variant x checkpoint budget (200, 500, 1000,
2000, small, large): archive and final-population mean fraction of exact vectors found, number of full-front
runs with Wilson 95 % intervals, median HV ratio (descriptive), Kaplan-Meier median unique evaluations to the
full front (right-censored at the large budget). Encoding effect per MOEA (E1R - E2 full-front proportion,
Newcombe 95 % CI; mean fraction difference with bootstrap 95 % CI, 10,000 resamples, seed 0), pooled over the
six MOEAs with and without MOEA/D; both for the archive and for the final population.
Outputs: p8_outcomes.csv, p8_time_to_front_km.csv, p8_encoding_effect.csv"""
import os
import numpy as np, pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C

def km_median(t, event):
    """Kaplan-Meier median of time-to-event with right censoring (event False = censored)."""
    o = np.argsort(t, kind='stable'); t = np.asarray(t)[o]; e = np.asarray(event)[o]; n = len(t); S = 1.0
    for i in range(n):
        if e[i]:
            S *= 1 - 1 / (n - i)
            if S <= 0.5: return float(t[i])
    return np.nan

def boot_diff(x, y, B=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x); y = np.asarray(y)
    d = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return np.quantile(d, [0.025, 0.975])

def main():
    parts = [p for p in ('p1_raw.csv', 'p2_raw.csv', 'p4_test_raw.csv') if os.path.exists(C.RES + p)]
    D = pd.concat([pd.read_csv(C.RES + p, dtype={'found_bits': str}) for p in parts], ignore_index=True)
    D = D[D.get('error').isna()] if 'error' in D else D
    D['full'] = D.frac_found >= 1 - 1e-12; D['pop_full'] = D.pop_frac_found >= 1 - 1e-12
    rows = []
    for (pt, ik, v, st, B), g in D.groupby(['part', 'instance', 'variant', 'setting', 'budget']):
        n = len(g); k = int(g.full.sum()); kp = int(g.pop_full.sum())
        lo, hi = C.wilson(k, n); plo, phi = C.wilson(kp, n)
        rows.append(dict(part=pt, instance=ik, variant=v, setting=st, budget=B, budget_level=g.budget_level.iloc[0], n=n,
                         archive_frac_mean=g.frac_found.mean(), archive_full=k, archive_full_lo=lo, archive_full_hi=hi,
                         pop_frac_mean=g.pop_frac_found.mean(), pop_full=kp, pop_full_lo=plo, pop_full_hi=phi,
                         archive_hv_median=g.hv_ratio.median(), pop_hv_median=g.pop_hv_ratio.median(),
                         unique_spent_median=g.n_unique_evals.median()))
    O = pd.DataFrame(rows); C.write_csv(O, 'p8_outcomes.csv')
    L = D[D.budget_level == 'large']
    km = []
    for (pt, ik, v, st), g in L.groupby(['part', 'instance', 'variant', 'setting']):
        t = g.evals_to_full_front.fillna(g.budget).to_numpy(); e = g.evals_to_full_front.notna().to_numpy()
        km.append(dict(part=pt, instance=ik, variant=v, setting=st, n=len(g), n_reached=int(e.sum()), km_median_evals_to_full=km_median(t, e)))
    C.write_csv(pd.DataFrame(km), 'p8_time_to_front_km.csv')
    E = []
    P1 = D[D.part == 'P1']
    for (ik, B), g in P1.groupby(['instance', 'budget']):
        for outcome, fcol, ffull in (('archive', 'frac_found', 'full'), ('final_population', 'pop_frac_found', 'pop_full')):
            pooled = {True: [[], []], False: [[], []]}
            for a in C.MOEAS:
                x = g[g.variant == f'{a}-E1R']; y = g[g.variant == f'{a}-E2']
                if x.empty or y.empty: continue
                d, dl, dh = C.newcombe_diff(int(x[ffull].sum()), len(x), int(y[ffull].sum()), len(y))
                bl, bh = boot_diff(x[fcol], y[fcol])
                E.append(dict(instance=ik, budget=B, outcome=outcome, alg=a, frac_E1R=x[fcol].mean(), frac_E2=y[fcol].mean(),
                              frac_diff=x[fcol].mean() - y[fcol].mean(), frac_diff_lo=bl, frac_diff_hi=bh,
                              full_E1R=int(x[ffull].sum()), full_E2=int(y[ffull].sum()), full_diff=d, full_diff_lo=dl, full_diff_hi=dh))
                for incl in (True, False):
                    if incl or a != 'MOEAD':
                        pooled[incl][0] += list(x[fcol]); pooled[incl][1] += list(y[fcol])
            for incl in (True, False):
                x, y = pooled[incl]
                if x:
                    bl, bh = boot_diff(x, y)
                    E.append(dict(instance=ik, budget=B, outcome=outcome, alg='pooled' + ('' if incl else '_without_MOEAD'),
                                  frac_E1R=np.mean(x), frac_E2=np.mean(y), frac_diff=np.mean(x) - np.mean(y), frac_diff_lo=bl, frac_diff_hi=bh))
    C.write_csv(pd.DataFrame(E), 'p8_encoding_effect.csv')
    print(O[O.budget_level == 'large'].head(30).to_string())

if __name__ == '__main__':
    main()
