"""Step 4 statistics: Friedman + mean ranks, Wilcoxon vs best with Holm, Vargha-Delaney A12,
medians/IQR/bootstrap CIs, Nemenyi critical difference. Reads results/raw_metrics.csv."""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

def a12(x, y):
    x = np.asarray(x); y = np.asarray(y)
    gt = (x[:, None] > y[None, :]).mean(); eq = (x[:, None] == y[None, :]).mean()
    return gt + 0.5 * eq

def boot_ci_median(x, B=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    meds = np.median(x[rng.integers(0, len(x), (B, len(x)))], 1)
    return np.quantile(meds, [0.025, 0.975])

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(1.0, run)
    return adj

def analyse(raw, metric='hv_ratio', higher_better=True):
    out_rank, out_agg, out_fr = [], [], []
    raw = raw.copy(); raw['variant'] = raw['alg'] + '-' + raw['enc']
    for (fd, B), g in raw.groupby(['feeder', 'budget']):
        W = g.pivot_table(index='seed', columns='variant', values=metric)
        W = W.dropna(axis=0)
        X = W.to_numpy(); k = X.shape[1]; N = X.shape[0]
        R = stats.rankdata(-X if higher_better else X, axis=1)  # 1 = best, ties averaged
        mr = R.mean(0)
        fr = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
        q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
        cd = q * np.sqrt(k * (k + 1) / (6 * N))
        best = W.columns[np.argmin(mr)]
        pv, a = [], []
        for j, v in enumerate(W.columns):
            if v == best: pv.append(np.nan); a.append(np.nan); continue
            xb, xv = W[best].to_numpy(), W[v].to_numpy()
            d = xb - xv
            p = 1.0 if np.all(d == 0) else stats.wilcoxon(xb, xv, zero_method='wilcox', alternative='two-sided').pvalue
            pv.append(p); a.append(a12(xb, xv) if higher_better else a12(-xb, -xv))
        mask = ~np.isnan(pv); padj = np.full(len(pv), np.nan); padj[mask] = holm(np.array(pv)[mask])
        out_fr.append(dict(feeder=fd, budget=B, metric=metric, k=k, n_seeds=N, friedman_chi2=fr.statistic,
                           friedman_p=fr.pvalue, nemenyi_cd=cd, best_variant=best, best_mean_rank=mr.min()))
        for j, v in enumerate(W.columns):
            x = W[v].to_numpy(); lo, hi = boot_ci_median(x)
            alg, enc = v.split('-')
            out_rank.append(dict(feeder=fd, budget=B, metric=metric, variant=v, alg=alg, enc=enc, mean_rank=mr[j],
                                 median=np.median(x), q25=np.quantile(x, .25), q75=np.quantile(x, .75),
                                 mean=x.mean(), boot_ci_lo=lo, boot_ci_hi=hi, min=x.min(), max=x.max(),
                                 wilcoxon_p_vs_best=pv[j], holm_p_vs_best=padj[j], A12_best_vs_this=a[j],
                                 is_best=(v == best), within_cd_of_best=(mr[j] - mr.min() <= cd)))
    return pd.DataFrame(out_rank), pd.DataFrame(out_fr)

if __name__ == '__main__':
    raw = pd.read_csv(os.path.join(RES, 'raw_metrics.csv'))
    allr, allf = [], []
    for metric, hb in [('hv_ratio', True), ('igd_plus', False), ('frac_found', True), ('gd', False)]:
        r, f = analyse(raw, metric, hb); allr.append(r); allf.append(f)
    R = pd.concat(allr); F = pd.concat(allf)
    R.sort_values(['metric', 'feeder', 'budget', 'mean_rank']).to_csv(os.path.join(RES, 'stats_ranks.csv'), index=False)
    F.to_csv(os.path.join(RES, 'stats_friedman.csv'), index=False)
    # aggregate table (all metrics) per variant
    raw['variant'] = raw['alg'] + '-' + raw['enc']
    agg = raw.groupby(['feeder', 'budget', 'alg', 'enc']).agg(
        hv_median=('hv_ratio', 'median'), hv_q25=('hv_ratio', lambda x: x.quantile(.25)), hv_q75=('hv_ratio', lambda x: x.quantile(.75)),
        igdp_median=('igd_plus', 'median'), gd_median=('gd', 'median'), frac_found_median=('frac_found', 'median'),
        frac_found_mean=('frac_found', 'mean'), runs_full_front=('frac_found', lambda x: int((x >= 1).sum())),
        runs_hv99=('hv_ratio', lambda x: int((x >= 0.99).sum())),
        evals_to_99hv_median=('evals_to_99hv', 'median'), evals_to_99hv_nreached=('evals_to_99hv', lambda x: int(x.notna().sum())),
        evals_to_full_median=('evals_to_full_front', 'median'), infeasible_evals_median=('n_infeasible_evals', 'median'),
        unique_cfgs_median=('n_unique_cfgs', 'median'), repair_checks_median=('repair_checks', 'median'),
        wall_s_median=('wall_s_full_run', 'median'), cpu_s_median=('cpu_s_full_run', 'median'), n_runs=('seed', 'count')).reset_index()
    agg.to_csv(os.path.join(RES, 'aggregate_metrics.csv'), index=False)
    print(F.to_string())
    print(R[R.metric == 'hv_ratio'].sort_values(['feeder', 'budget', 'mean_rank'])[['feeder', 'budget', 'variant', 'mean_rank', 'median', 'q25', 'q75', 'holm_p_vs_best', 'A12_best_vs_this']].to_string())
