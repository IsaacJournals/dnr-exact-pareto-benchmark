"""Reliability-parameter sensitivity of the exact fronts (R0 base vs R1, R2).
Output: results/sensitivity_fronts.csv"""
import os
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

rows = []
for fd in ['33', '69']:
    df = pd.read_parquet(os.path.join(RES, f'configs_{fd}.parquet')); ok = df[df.conv]
    sets = {}
    for R in ['R0', 'R1', 'R2']:
        for kind, col in [('ENS', f'ENS_{R}'), ('SAIDI', f'SAIDI_{R}')]:
            key = ('F2E' if kind == 'ENS' else 'F2S') + ('' if R == 'R0' else f'_{R}')
            fr = pd.read_csv(os.path.join(RES, f'front_{fd}_{key}_U.csv'))
            sets[(R, kind)] = set(fr.cfg_id)
            rho = stats.spearmanr(ok['loss_kw'], ok[col]).statistic
            imin = ok['loss_kw'].idxmin(); jmin = ok[col].idxmin()
            rows.append(dict(feeder=fd, rel_set=R, reliability_obj=kind, objset=key, n_feasible=len(ok),
                             front_configs=len(fr), front_unique=fr['vec_id'].nunique(),
                             front_share_of_feasible_pct=100 * len(fr) / len(ok),
                             spearman_loss_vs_rel_allcfgs=rho,
                             minloss_on_front=bool(np.isclose(fr.loss_kw.min(), ok.loss_kw.min(), rtol=0, atol=1e-6)),
                             n_minloss_ties=int(np.isclose(ok.loss_kw, ok.loss_kw.min(), rtol=0, atol=1e-6).sum()),
                             loss_range_on_front_pct=100 * (fr.loss_kw.max() - fr.loss_kw.min()) / fr.loss_kw.min(),
                             rel_range_on_front_pct=100 * (fr[col].max() - fr[col].min()) / fr[col].min(),
                             rel_reduction_vs_minloss_endpoint_pct=100 * (fr.loc[fr.loss_kw.idxmin(), col] - fr[col].min()) / fr.loc[fr.loss_kw.idxmin(), col],
                             loss_increase_at_min_rel_pct=100 * (fr.loc[fr[col].idxmin(), 'loss_kw'] - fr.loss_kw.min()) / fr.loss_kw.min(),
                             front_min_vmin=fr.vmin.min(), front_all_vmin_ge_090=bool((fr.vmin >= 0.90).all())))
    for kind in ['ENS', 'SAIDI']:
        for R in ['R1', 'R2']:
            a, b = sets[('R0', kind)], sets[(R, kind)]
            rows.append(dict(feeder=fd, rel_set=f'R0vs{R}', reliability_obj=kind, objset='jaccard',
                             jaccard_front_configs=len(a & b) / len(a | b), shared_configs=len(a & b)))
out = pd.DataFrame(rows); out.to_csv(os.path.join(RES, 'sensitivity_fronts.csv'), index=False)
print(out.to_string())
