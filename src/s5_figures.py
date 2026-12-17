"""Step 6: figures (PDF + 300-dpi PNG) drawn from saved CSV/parquet; one CSV per figure."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 9,
                     'axes.labelsize': 9, 'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight',
                     'pdf.fonttype': 42})
OK = ['#000000', '#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7']
ALG_ORDER = ['NSGA2', 'NSGA3', 'SPEA2', 'MOEAD', 'SMSEMOA', 'AGEMOEA', 'RS', 'PLS']
ALG_LABEL = {'NSGA2': 'NSGA-II', 'NSGA3': 'NSGA-III', 'SPEA2': 'SPEA2', 'MOEAD': 'MOEA/D', 'SMSEMOA': 'SMS-EMOA',
             'AGEMOEA': 'AGE-MOEA', 'RS': 'Random search', 'PLS': 'Pareto local search'}
ALG_COL = dict(zip(ALG_ORDER, [OK[5], OK[2], OK[3], OK[6], OK[7], OK[1], '#999999', OK[0]]))
ENC_LABEL = {'E1R': 'loop-integer + repair', 'E1P': 'loop-integer + penalty', 'E2': 'random-key (Kruskal)', 'tree': 'tree moves'}
FEEDER = {'33': '33-bus', '69': '69-bus'}

def save(fig, name, df=None):
    fig.savefig(os.path.join(FIG, name + '.pdf')); fig.savefig(os.path.join(FIG, name + '.png'), dpi=300)
    plt.close(fig)
    if df is not None: df.to_csv(os.path.join(FIG, name + '.csv'), index=False)

def vlabel(v):
    a, e = v.split('-')
    return f"{ALG_LABEL[a]} [{ {'E1R': 'E1-R', 'E1P': 'E1-P', 'E2': 'E2', 'tree': 'tree'}[e] }]"

# (a) all configurations Ploss vs ENS with exact front ---------------------------------
def fig_a():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9)); out = []
    for ax, fd in zip(axs, ['33', '69']):
        df = pd.read_parquet(os.path.join(RES, f'configs_{fd}.parquet')); ok = df[df.conv]
        fr = pd.read_csv(os.path.join(RES, f'front_{fd}_F2E_U.csv'))
        v90 = ok.vmin >= 0.90
        ax.scatter(ok.loss_kw[~v90], ok.ENS_R0[~v90] / 1000, s=1, c='#c8c8c8', lw=0, rasterized=True, label='Vmin < 0.90 p.u.')
        ax.scatter(ok.loss_kw[v90], ok.ENS_R0[v90] / 1000, s=1, c='#7fa7c9', lw=0, rasterized=True, label='Vmin ≥ 0.90 p.u.')
        ax.plot(fr.loss_kw, fr.ENS_R0 / 1000, 'o-', ms=3.5, c=OK[6], lw=1, label=f'exact Pareto front ({len(fr)} points)')
        ax.set_xscale('log'); ax.set_xlabel('Active power loss (kW)'); ax.set_ylabel('ENS (MWh/yr)')
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
        tk = [100, 200, 500, 1000, 2000]; ax.xaxis.set_major_locator(FixedLocator(tk)); ax.set_xticklabels([str(t) for t in tk])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.text(0.02, 0.97, f'{FEEDER[fd]}: {len(ok):,} feasible of {len(df):,} radial', transform=ax.transAxes, va='top', fontsize=8)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], ls='', marker='o', ms=3, c='#c8c8c8'), Line2D([], [], ls='', marker='o', ms=3, c='#7fa7c9'),
              Line2D([], [], marker='o', ms=3, c=OK[6], lw=1)]
        ax.legend(hs, ['Vmin < 0.90 p.u.', 'Vmin ≥ 0.90 p.u.', f'exact Pareto front ({len(fr)} points)'], loc='lower right', frameon=False)
        # inset zoom
        ins = ax.inset_axes([0.55, 0.42, 0.42, 0.33])
        z = ok[(ok.loss_kw <= fr.loss_kw.max() * 1.15) & (ok.ENS_R0 <= fr.ENS_R0.max() * 1.03)]
        ins.scatter(z.loss_kw, z.ENS_R0 / 1000, s=2, c='#7fa7c9', lw=0, rasterized=True)
        ins.plot(fr.loss_kw, fr.ENS_R0 / 1000, 'o-', ms=2.5, c=OK[6], lw=0.8)
        ins.tick_params(labelsize=6)
        f2 = fr[['cfg_id', 'loss_kw', 'ENS_R0', 'SAIDI_R0', 'vmin'] + [c for c in fr.columns if c.startswith('open')]].copy(); f2['feeder'] = fd
        out.append(f2)
    save(fig, 'fig_a_landscape_front', pd.concat(out))

# (b) tri-objective front pairwise --------------------------------------------------------
def fig_b():
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4)); out = []
    pairs = [('loss_kw', 'ENS_R0', 'Loss (kW)', 'ENS (MWh/yr)'), ('loss_kw', 'SAIDI_R0', 'Loss (kW)', 'SAIDI (h/cust·yr)'),
             ('ENS_R0', 'SAIDI_R0', 'ENS (MWh/yr)', 'SAIDI (h/cust·yr)')]
    for r, fd in enumerate(['33', '69']):
        f3 = pd.read_csv(os.path.join(RES, f'front_{fd}_F3_U.csv'))
        f2 = set(pd.read_csv(os.path.join(RES, f'front_{fd}_F2E_U.csv')).cfg_id)
        f2s = set(pd.read_csv(os.path.join(RES, f'front_{fd}_F2S_U.csv')).cfg_id)
        inF2 = f3.cfg_id.isin(f2); inF2S = f3.cfg_id.isin(f2s)
        for c, (x, y, xl, yl) in enumerate(pairs):
            ax = axs[r, c]; sx = 1000 if x.startswith('ENS') else 1; sy = 1000 if y.startswith('ENS') else 1
            ax.scatter(f3[x] / sx, f3[y] / sy, s=18, facecolors='none', edgecolors=OK[0], lw=0.8, label='F3 (loss, ENS, SAIDI)')
            ax.scatter(f3[x][inF2] / sx, f3[y][inF2] / sy, s=7, c=OK[6], label='also on F2 (loss, ENS)')
            ax.scatter(f3[x][inF2S] / sx, f3[y][inF2S] / sy, s=30, marker='+', c=OK[5], lw=0.8, label='also on F2 (loss, SAIDI)')
            ax.set_xlabel(xl); ax.set_ylabel(yl)
            if c == 0: ax.text(0.97, 0.97, FEEDER[fd], transform=ax.transAxes, ha='right', va='top')

        g = f3.copy(); g['feeder'] = fd; g['on_F2E'] = inF2; g['on_F2S'] = inF2S; out.append(g)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.legend(h, l, loc='upper center', ncol=3, frameon=False)
    save(fig, 'fig_b_triobjective_front', pd.concat(out))

# (c) HV ratio box plots ---------------------------------------------------------------------
def variants(raw):
    v = []
    for a in ALG_ORDER:
        for e in ['E1R', 'E1P', 'E2', 'tree']:
            if ((raw.alg == a) & (raw.enc == e)).any(): v.append(f'{a}-{e}')
    return v

def fig_c(raw):
    raw = raw.copy(); raw['variant'] = raw.alg + '-' + raw.enc; V = variants(raw)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4), sharey=True)
    for i, fd in enumerate(['33', '69']):
        for j, lvl in enumerate(['small', 'large']):
            ax = axs[i, j]; g = raw[(raw.feeder.astype(str) == fd) & (raw.budget_level == lvl)]
            data = [g[g.variant == v].hv_ratio.to_numpy() for v in V]
            bp = ax.boxplot(data, orientation='horizontal', widths=0.6, patch_artist=True, showfliers=True,
                            flierprops=dict(ms=2, mec='#555555'), medianprops=dict(color='k', lw=1))
            for patch, v in zip(bp['boxes'], V):
                patch.set_facecolor(ALG_COL[v.split('-')[0]]); patch.set_alpha(0.75)
                e = v.split('-')[1]; patch.set_hatch({'E1R': '', 'E1P': '////', 'E2': '....', 'tree': ''}[e])
            ax.set_yticks(range(1, len(V) + 1)); ax.set_yticklabels([vlabel(v) for v in V], fontsize=6.5)
            ax.invert_yaxis(); ax.axvline(1.0, c='k', lw=0.5, ls=':')
            ax.set_xlabel(f'HV ratio, {FEEDER[fd]}, {int(g.budget.iloc[0]):,} evaluations')
    fig.tight_layout()
    save(fig, 'fig_c_hv_box', raw[['feeder', 'budget', 'alg', 'enc', 'seed', 'hv_ratio']])

# (d) anytime curves ----------------------------------------------------------------------------
def fig_d(cur):
    cur = cur.copy(); cur['feeder'] = cur.feeder.astype(str)
    agg = cur.groupby(['feeder', 'alg', 'enc', 'evals']).hv_ratio.quantile([.25, .5, .75]).unstack().reset_index()
    agg.columns = ['feeder', 'alg', 'enc', 'evals', 'q25', 'median', 'q75']
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    for i, fd in enumerate(['33', '69']):
        for j, enc in enumerate(['E1R', 'E1P', 'E2']):
            ax = axs[i, j]
            for a in ALG_ORDER:
                e = 'tree' if a == 'PLS' else enc
                g = agg[(agg.feeder == fd) & (agg.alg == a) & (agg.enc == e)]
                if g.empty: continue
                ax.plot(g.evals, g['median'], c=ALG_COL[a], lw=1, ls='--' if a == 'PLS' else '-', label=ALG_LABEL[a])
                ax.fill_between(g.evals, g.q25, g.q75, color=ALG_COL[a], alpha=0.15, lw=0)
            ax.set_xscale('log'); ax.set_ylim(0.3, 1.01); ax.axhline(0.99, c='k', lw=0.4, ls=':')
            ax.set_xlabel('Objective evaluations');
            if j == 0: ax.set_ylabel(f'HV ratio ({FEEDER[fd]})')
            if i == 0: ax.text(0.03, 0.04, ENC_LABEL[enc], transform=ax.transAxes, fontsize=7.5)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=7)
    save(fig, 'fig_d_anytime_hv', agg)

# (e) fraction of exact points found ------------------------------------------------------------
def fig_e(raw):
    raw = raw.copy(); raw['variant'] = raw.alg + '-' + raw.enc; V = variants(raw)
    agg = raw.groupby(['feeder', 'budget_level', 'budget', 'variant']).frac_found.agg(['mean', 'median',
          lambda x: x.quantile(.25), lambda x: x.quantile(.75), lambda x: (x >= 1).mean()]).reset_index()
    agg.columns = ['feeder', 'budget_level', 'budget', 'variant', 'mean', 'median', 'q25', 'q75', 'share_runs_full_front']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    y = np.arange(len(V))
    for ax, fd in zip(axs, ['33', '69']):
        for k, (lvl, off, alpha) in enumerate([('small', -0.2, 0.45), ('large', 0.2, 0.95)]):
            g = agg[(agg.feeder.astype(str) == fd) & (agg.budget_level == lvl)].set_index('variant').reindex(V)
            ax.barh(y + off, g['mean'], height=0.38, color=[ALG_COL[v.split('-')[0]] for v in V], alpha=alpha,
                    label=f"{int(g.budget.dropna().iloc[0]):,} evaluations")
        ax.set_yticks(y); ax.set_yticklabels([vlabel(v) for v in V], fontsize=6.5); ax.invert_yaxis()
        ax.set_xlabel(f'Mean fraction of exact points found, {FEEDER[fd]}'); ax.set_xlim(0, 1)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.09), ncol=2)
    fig.tight_layout(); save(fig, 'fig_e_fraction_found', agg)

# (f) mean ranks with Nemenyi CD ---------------------------------------------------------------
def fig_f():
    R = pd.read_csv(os.path.join(RES, 'stats_ranks.csv')); F = pd.read_csv(os.path.join(RES, 'stats_friedman.csv'))
    R = R[R.metric == 'hv_ratio']; F = F[F.metric == 'hv_ratio']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4), sharex=True)
    for i, fd in enumerate(['33', '69']):
        for j, lvl in enumerate(sorted(R[R.feeder.astype(str) == fd].budget.unique())):
            ax = axs[i, j]; g = R[(R.feeder.astype(str) == fd) & (R.budget == lvl)].sort_values('mean_rank')
            fr = F[(F.feeder.astype(str) == fd) & (F.budget == lvl)].iloc[0]
            yy = np.arange(len(g))
            ax.barh(yy, g.mean_rank, color=[ALG_COL[a] for a in g.alg], alpha=0.8, height=0.7)
            best = g.mean_rank.min()
            ax.axvspan(best, best + fr.nemenyi_cd, color='k', alpha=0.08, lw=0)
            for k, (_, r) in enumerate(g.iterrows()):
                if not r.is_best and r.holm_p_vs_best >= 0.05:
                    ax.text(r.mean_rank + 0.2, k, 'n.s.', va='center', fontsize=6)
            ax.set_yticks(yy); ax.set_yticklabels([vlabel(v) for v in g.variant], fontsize=6.5); ax.invert_yaxis()
            ax.set_xlabel(f'Friedman mean rank of HV ratio ({FEEDER[fd]}, {int(lvl):,} evals)')
            ax.text(0.97, 0.97, f'χ² = {fr.friedman_chi2:.1f}, p = {fr.friedman_p:.1e}\nNemenyi CD = {fr.nemenyi_cd:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=6.5)
    fig.tight_layout(); save(fig, 'fig_f_mean_ranks', R)

# (g) scaling -------------------------------------------------------------------------------------
def fig_g():
    st = pd.read_csv(os.path.join(RES, 'spanning_tree_counts.csv'))
    en = json.load(open(os.path.join(RES, 'enumeration_summary.json')))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axs[0]
    ax.bar(st.feeder.astype(str) + '-bus', st.log10_trees, color=[OK[5], OK[5], '#999999'])
    for k, r in st.iterrows():
        ax.text(k, r.log10_trees + 0.2, f"{int(r.spanning_trees):.3g}" if r.log10_trees > 6 else f"{int(r.spanning_trees):,}", ha='center', fontsize=7.5)
    ax.set_ylabel('log10 (number of radial configurations)'); ax.set_ylim(0, 17.5)
    ax = axs[1]
    n = np.array([e['n_radial'] for e in en]); t = np.array([e['t_enumerate_s'] + e['t_powerflow_reliability_s'] for e in en])
    ax.loglog(n, t, 'o', c=OK[5]);
    for e, ni, ti in zip(en, n, t): ax.text(ni * 1.15, ti, f"{e['feeder']}-bus\n{ti:.0f} s", fontsize=7.5, va='center')
    per = t / n
    ax.set_xlabel('Radial configurations evaluated'); ax.set_ylabel('Wall-clock time (s), 4 processes')
    ax.set_xlim(1e4, 3e6); ax.set_ylim(1, 1e3)
    df = st.copy(); df['n_radial_enumerated'] = list(n) + [np.nan]; df['t_enum_plus_eval_s'] = list(t) + [np.nan]
    df['t_per_config_ms'] = list(per * 1000) + [np.nan]
    fig.tight_layout(); save(fig, 'fig_g_scaling', df)

# (h) sensitivity of fronts to reliability parameters -------------------------------------------
def fig_h():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8)); out = []
    for ax, fd in zip(axs, ['33', '69']):
        for R, c, mk in [('R0', OK[6], 'o'), ('R1', OK[5], 's'), ('R2', OK[3], '^')]:
            key = 'F2E' + ('' if R == 'R0' else f'_{R}')
            fr = pd.read_csv(os.path.join(RES, f'front_{fd}_{key}_U.csv'))
            col = f'ENS_{R}'; e = fr[col] / fr[col].min()
            u = fr.drop_duplicates('vec_id')
            ax.plot(u.loss_kw, u[col] / fr[col].min(), marker=mk, ms=3, lw=0.9, c=c,
                    label=f'{R}: {len(u)} vectors / {len(fr)} configs')
            g = fr[['cfg_id', 'loss_kw', col, 'vec_id']].copy(); g['feeder'] = fd; g['rel_set'] = R; out.append(g)
        ax.set_xlabel('Active power loss (kW)'); ax.set_ylabel('ENS / min ENS on front')
        ax.text(0.97, 0.97, FEEDER[fd], transform=ax.transAxes, ha='right', va='top'); ax.legend(frameon=False, fontsize=7, loc='center right')
    fig.tight_layout(); save(fig, 'fig_h_sensitivity_fronts', pd.concat(out))

if __name__ == '__main__':
    fig_a(); fig_b(); fig_g(); fig_h()
    rawp = os.path.join(RES, 'raw_metrics.csv')
    if os.path.exists(rawp):
        raw = pd.read_csv(rawp); raw['feeder'] = raw.feeder.astype(str)
        fig_c(raw); fig_e(raw)
        cur = pd.read_csv(os.path.join(RES, 'anytime_curves.csv.gz')); fig_d(cur)
        if os.path.exists(os.path.join(RES, 'stats_ranks.csv')): fig_f()
    print('figures done')
