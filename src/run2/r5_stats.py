"""Run 2, step 5: statistics (pre-declared in results/run2/PROTOCOL.md).
Per instance and budget: Friedman (blocks = seeds) over all variants, Nemenyi CD, Wilcoxon signed-rank
best vs each other with Holm, Vargha-Delaney A12, median/IQR/bootstrap 95 % CI (primary metric archive
HV ratio; secondary metrics descriptive). PLS vs every other variant (Wilcoxon + Holm, A12).
Across the six bi-objective instances: mean rank of per-instance median archive HV ratio, Friedman with
instances as blocks, Nemenyi CD (variants common to all six instances).
Secondary sensitivity: run-1 raw-evaluation accounting (re-used, not re-run) vs run-2 unique accounting.
Outputs (results/run2/): aggregate_run2.csv, stats_friedman_run2.csv, stats_ranks_run2.csv,
pls_comparison.csv, across_instance_ranks.csv, across_instance_friedman.csv, encoding_effect.csv,
accounting_sensitivity.csv, accounting_sensitivity_ranks.csv."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C

def a12(x, y):
    x = np.asarray(x); y = np.asarray(y)
    return (x[:, None] > y[None, :]).mean() + 0.5 * (x[:, None] == y[None, :]).mean()

def boot_ci_median(x, B=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    return np.quantile(np.median(x[rng.integers(0, len(x), (B, len(x)))], 1), [0.025, 0.975])

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p, kind='stable'); adj = np.empty(n); run = 0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(1.0, run)
    return adj

def wil(x, y):
    return 1.0 if np.all(np.asarray(x) == np.asarray(y)) else stats.wilcoxon(x, y, zero_method='wilcox', alternative='two-sided').pvalue

def nemenyi_cd(k, N, alpha=0.05):
    return stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))

METRICS = [('hv_ratio', True), ('igd_plus', False), ('frac_found', True), ('gd', False), ('pop_hv_ratio', True), ('pop_frac_found', True)]

def load_raw():
    R = []
    for k in C.INSTANCES:
        f = C.OUT_RES + f'raw_{k}.csv'
        if os.path.exists(f): R.append(pd.read_csv(f, dtype={'found_bits': str}))
    R = pd.concat(R, ignore_index=True); R['variant'] = R['alg'] + '-' + R['enc']
    return R

def per_instance(R):
    ranks, fr, pls = [], [], []
    for metric, hb in METRICS:
        for (ik, B), g in R.groupby(['instance', 'budget']):
            W = g.pivot_table(index='seed', columns='variant', values=metric).dropna(axis=0)
            X = W.to_numpy(); k = X.shape[1]; N = X.shape[0]
            Rk = stats.rankdata(-X if hb else X, axis=1); mr = Rk.mean(0)
            f = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
            cd = nemenyi_cd(k, N); best = W.columns[np.argmin(mr)]
            pv, aa = [], []
            for v in W.columns:
                if v == best: pv.append(np.nan); aa.append(np.nan); continue
                pv.append(wil(W[best], W[v])); aa.append(a12(W[best], W[v]) if hb else a12(-W[best], -W[v]))
            msk = ~np.isnan(pv); padj = np.full(len(pv), np.nan); padj[msk] = holm(np.array(pv)[msk])
            fr.append(dict(instance=ik, budget=B, budget_level=g.budget_level.iloc[0], metric=metric, k=k, n_seeds=N,
                           friedman_chi2=f.statistic, friedman_p=f.pvalue, nemenyi_cd=cd, best_variant=best, best_mean_rank=mr.min(),
                           variants_tied_at_best_rank='|'.join(W.columns[np.abs(mr - mr.min()) < 1e-9]),
                           n_variants_within_cd=int((mr - mr.min() <= cd).sum()),
                           n_variants_not_sig_worse_holm=int(1 + np.sum(~(padj[msk] < 0.05)))))
            for j, v in enumerate(W.columns):
                x = W[v].to_numpy(); lo, hi = boot_ci_median(x)
                ranks.append(dict(instance=ik, budget=B, budget_level=g.budget_level.iloc[0], metric=metric, variant=v,
                                  alg=v.split('-')[0], enc=v.split('-')[1], mean_rank=mr[j], median=np.median(x),
                                  q25=np.quantile(x, .25), q75=np.quantile(x, .75), mean=x.mean(), boot_ci_lo=lo, boot_ci_hi=hi,
                                  min=x.min(), max=x.max(), wilcoxon_p_vs_best=pv[j], holm_p_vs_best=padj[j],
                                  A12_best_vs_this=aa[j], is_best=(v == best), within_cd_of_best=(mr[j] - mr.min() <= cd),
                                  sig_worse_than_best_holm=bool(padj[j] < 0.05) if not np.isnan(padj[j]) else False))
            if metric == 'hv_ratio':
                others = [v for v in W.columns if v != 'PLS-tree']
                p = [wil(W['PLS-tree'], W[v]) for v in others]; pa = holm(p)
                for v, p_, pa_ in zip(others, p, pa):
                    pls.append(dict(instance=ik, budget=B, budget_level=g.budget_level.iloc[0], other=v,
                                    pls_median=np.median(W['PLS-tree']), other_median=np.median(W[v]),
                                    pls_mean=W['PLS-tree'].mean(), other_mean=W[v].mean(),
                                    wilcoxon_p=p_, holm_p=pa_, A12_pls_vs_other=a12(W['PLS-tree'], W[v]),
                                    pls_rank=float(mr[list(W.columns).index('PLS-tree')]),
                                    other_rank=float(mr[list(W.columns).index(v)]),
                                    pls_significantly_better=bool(pa_ < 0.05 and a12(W['PLS-tree'], W[v]) > 0.5),
                                    pls_significantly_worse=bool(pa_ < 0.05 and a12(W['PLS-tree'], W[v]) < 0.5)))
    return pd.DataFrame(ranks), pd.DataFrame(fr), pd.DataFrame(pls)

def aggregate(R):
    g = R.groupby(['instance', 'budget', 'budget_level', 'alg', 'enc', 'variant', 'setting'])
    A = g.agg(n_runs=('seed', 'count'), hv_median=('hv_ratio', 'median'), hv_q25=('hv_ratio', lambda x: x.quantile(.25)),
              hv_q75=('hv_ratio', lambda x: x.quantile(.75)), hv_mean=('hv_ratio', 'mean'),
              igdp_median=('igd_plus', 'median'), gd_median=('gd', 'median'),
              frac_found_median=('frac_found', 'median'), frac_found_mean=('frac_found', 'mean'),
              runs_full_front=('frac_found', lambda x: int((x >= 1 - 1e-12).sum())),
              runs_hv99=('hv_ratio', lambda x: int((x >= 0.99 - 1e-12).sum())),
              pop_hv_median=('pop_hv_ratio', 'median'), pop_hv_mean=('pop_hv_ratio', 'mean'),
              pop_frac_found_mean=('pop_frac_found', 'mean'), pop_igdp_median=('pop_igd_plus', 'median'),
              pop_gd_median=('pop_gd', 'median'),
              evals_to_99hv_median=('evals_to_99hv', 'median'), evals_to_99hv_nreached=('evals_to_99hv', lambda x: int(x.notna().sum())),
              evals_to_full_median=('evals_to_full_front', 'median'), evals_to_full_nreached=('evals_to_full_front', lambda x: int(x.notna().sum())),
              unique_evals_median=('n_unique_evals', 'median'), unique_evals_min=('n_unique_evals', 'min'),
              runs_budget_spent=('budget_spent', 'sum'), runs_hit_raw_cap=('hit_raw_cap', 'sum'),
              raw_evals_median=('n_raw_evals', 'median'), infeasible_evals_median=('n_infeasible_evals', 'median'),
              repair_checks_median=('repair_checks', 'median'), wall_s_median=('wall_s_full_run', 'median'),
              cpu_s_sum=('cpu_s_full_run', 'sum')).reset_index()
    A['raw_per_unique_median'] = A.raw_evals_median / A.unique_evals_median
    return A

def across(R):
    """Mean rank over the six bi-objective instances of per-instance median archive HV ratio."""
    out_r, out_f = [], []
    for lvl in ['small', 'large']:
        G = R[(R.instance.isin(C.BI6)) & (R.budget_level == lvl)]
        M = G.groupby(['instance', 'variant']).hv_ratio.median().unstack()
        M = M.dropna(axis=1)       # variants present on all six instances
        X = M.to_numpy(); n, k = X.shape
        Rk = stats.rankdata(-X, axis=1); mr = Rk.mean(0)
        f = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
        cd = nemenyi_cd(k, n)
        out_f.append(dict(budget_level=lvl, n_instances=n, k_variants=k, friedman_chi2=f.statistic, friedman_p=f.pvalue,
                          nemenyi_cd=cd, best_variant=M.columns[np.argmin(mr)], best_mean_rank=mr.min(),
                          variants_tied_at_best_rank='|'.join(M.columns[np.abs(mr - mr.min()) < 1e-9]),
                          variants='|'.join(M.columns)))
        for j, v in enumerate(M.columns):
            d = dict(budget_level=lvl, variant=v, alg=v.split('-')[0], enc=v.split('-')[1], mean_rank=mr[j],
                     within_cd_of_best=bool(mr[j] - mr.min() <= cd), mean_of_median_hv=X[:, j].mean())
            for i, ik in enumerate(M.index): d[f'rank_{ik}'] = Rk[i, j]; d[f'median_hv_{ik}'] = X[i, j]
            out_r.append(d)
        # tri-objective + E1P variants: descriptive ranks on the subsets where present
    return pd.DataFrame(out_r), pd.DataFrame(out_f)

def encoding_effect(A):
    M = A[A.alg.isin(C.MOEAS)]
    return M.groupby(['instance', 'budget', 'budget_level', 'enc']).agg(
        median_of_variant_median_hv=('hv_median', 'median'), mean_frac_found=('frac_found_mean', 'mean'),
        median_of_variant_median_pop_hv=('pop_hv_median', 'median'), mean_runs_full_front=('runs_full_front', 'mean'),
        median_unique_evals=('unique_evals_median', 'median'), total_runs_hit_raw_cap=('runs_hit_raw_cap', 'sum'),
        n_variants=('variant', 'count')).reset_index()

def accounting_sensitivity(ranks2):
    """run-1 (raw evaluations, untuned S1) vs run-2 (unique evaluations, tuned) on 33-R0 / 69-R0."""
    r1 = pd.read_csv(os.path.join(C.IN_RES, 'stats_ranks.csv')); r1 = r1[r1.metric == 'hv_ratio']
    a1 = pd.read_csv(os.path.join(C.IN_RES, 'aggregate_metrics.csv'))
    rows, rk = [], []
    for fd, ik in [(33, '33-R0'), (69, '69-R0')]:
        for B in C.BUDGETS[str(fd)]:
            x1 = r1[(r1.feeder == fd) & (r1.budget == B)].set_index('variant')
            x2 = ranks2[(ranks2.instance == ik) & (ranks2.budget == B) & (ranks2.metric == 'hv_ratio')].set_index('variant')
            common = sorted(set(x1.index) & set(x2.index))
            rho = stats.spearmanr(x1.loc[common, 'mean_rank'], x2.loc[common, 'mean_rank']).correlation
            ag = a1[(a1.feeder == fd) & (a1.budget == B)].copy(); ag['variant'] = ag.alg + '-' + ag.enc
            rows.append(dict(instance=ik, budget=B, n_common_variants=len(common), spearman_mean_rank_run1_vs_run2=rho,
                             best_run1=x1.mean_rank.idxmin(), best_run2=x2.mean_rank.idxmin(),
                             pls_rank_run1=x1.loc['PLS-tree', 'mean_rank'], pls_rank_run2=x2.loc['PLS-tree', 'mean_rank'],
                             pls_median_hv_run1=x1.loc['PLS-tree', 'median'], pls_median_hv_run2=x2.loc['PLS-tree', 'median']))
            for v in common:
                u1 = ag.set_index('variant').loc[v, 'unique_cfgs_median'] if v in set(ag.variant) else np.nan
                rk.append(dict(instance=ik, budget=B, variant=v, mean_rank_run1_raw=x1.loc[v, 'mean_rank'],
                               mean_rank_run2_unique=x2.loc[v, 'mean_rank'], median_hv_run1_raw=x1.loc[v, 'median'],
                               median_hv_run2_unique=x2.loc[v, 'median'], run1_unique_cfgs_median_within_raw_budget=u1))
    return pd.DataFrame(rows), pd.DataFrame(rk)

if __name__ == '__main__':
    R = load_raw()
    ranks, fr, pls = per_instance(R)
    ranks.sort_values(['metric', 'instance', 'budget', 'mean_rank']).to_csv(C.OUT_RES + 'stats_ranks_run2.csv', index=False)
    fr.to_csv(C.OUT_RES + 'stats_friedman_run2.csv', index=False)
    pls.to_csv(C.OUT_RES + 'pls_comparison.csv', index=False)
    A = aggregate(R); A.to_csv(C.OUT_RES + 'aggregate_run2.csv', index=False)
    ar, af = across(R); ar.to_csv(C.OUT_RES + 'across_instance_ranks.csv', index=False); af.to_csv(C.OUT_RES + 'across_instance_friedman.csv', index=False)
    encoding_effect(A).to_csv(C.OUT_RES + 'encoding_effect.csv', index=False)
    s1, s2 = accounting_sensitivity(ranks)
    s1.to_csv(C.OUT_RES + 'accounting_sensitivity.csv', index=False); s2.to_csv(C.OUT_RES + 'accounting_sensitivity_ranks.csv', index=False)
    print(fr[fr.metric == 'hv_ratio'].to_string()); print(af.to_string()); print(s1.to_string())
