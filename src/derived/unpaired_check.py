"""Unpaired sensitivity check of the per-instance comparison (review round 1, 2026-12-17).
Reads results/run2/raw_*.csv and stats_friedman_run2.csv; treats the 30 runs of each variant as
independent samples (no pairing by seed). For each instance and budget, archive HV ratio:
Kruskal-Wallis test over all variants; two-sided Mann-Whitney U test of the best-ranked variant
(same variant as in the Friedman analysis) against every other variant, Holm-adjusted; count of
variants not significantly worse (including the best). Writes results/derived_manuscript/unpaired_sensitivity.csv.
Run from the project root: python3 -I manuscript/derived/unpaired_check.py"""
import glob, os
import numpy as np, pandas as pd
from scipy import stats
R2 = 'results/run2/'
def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p, kind='stable'); adj = np.empty(n); run = 0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(1.0, run)
    return adj
R = pd.concat([pd.read_csv(f, dtype={'found_bits': str}) for f in sorted(glob.glob(R2 + 'raw_*.csv'))], ignore_index=True)
R['variant'] = R['alg'] + '-' + R['enc']
F = pd.read_csv(R2 + 'stats_friedman_run2.csv'); F = F[F.metric == 'hv_ratio']
out = []
for r in F.itertuples():
    g = R[(R.instance == r.instance) & (R.budget == r.budget)]
    groups = {v: x['hv_ratio'].to_numpy() for v, x in g.groupby('variant')}
    kw = stats.kruskal(*groups.values())
    best = r.best_variant; others = [v for v in groups if v != best]
    p = []
    for v in others:
        a, b = groups[best], groups[v]
        p.append(1.0 if np.all(a == a[0]) and np.all(b == a[0]) else stats.mannwhitneyu(a, b, alternative='two-sided').pvalue)
    pa = holm(p)
    out.append(dict(instance=r.instance, budget=r.budget, budget_level=r.budget_level, k=len(groups), best_variant=best,
                    kruskal_H=kw.statistic, kruskal_p=kw.pvalue,
                    n_not_sig_worse_mannwhitney_holm=int(1 + np.sum(pa >= 0.05)),
                    n_not_sig_worse_wilcoxon_holm=int(r.n_variants_not_sig_worse_holm)))
os.makedirs('results/derived_manuscript', exist_ok=True)
D = pd.DataFrame(out); D.to_csv('results/derived_manuscript/unpaired_sensitivity.csv', index=False)
print(D.to_string())
