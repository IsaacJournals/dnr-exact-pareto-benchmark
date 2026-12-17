"""Run 2, step 6: figures. Each figure is built in two stages: make_* writes the exact plotted data to
figures/run2/<name>.csv; plot_* reads ONLY that CSV and writes <name>.pdf and <name>.png (300 dpi).
`python r6_figures.py --verify` re-plots every figure from its CSV into a temporary folder and compares
the PNG pixels with the saved PNG (figure_regeneration_check.csv).
Serif font, no in-plot titles, units on axes."""
import os, sys, tempfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.bbox': 'tight', 'svg.hashsalt': 'run2'})
FIG = C.OUT_FIG
INST7 = ['33-R0', '33-R1', '33-R2', '69-R0', '69-R1', '69-R2', '69-R0-F3']
VORDER = [f'{a}-{e}' for a in C.MOEAS for e in C.ENCS] + ['RS-E1R', 'RS-E1P', 'RS-E2', 'PLS-tree']
ALG_LABEL = {'NSGA2': 'NSGA-II', 'NSGA3': 'NSGA-III', 'SPEA2': 'SPEA2', 'MOEAD': 'MOEA/D', 'SMSEMOA': 'SMS-EMOA',
             'AGEMOEA': 'AGE-MOEA', 'RS': 'Random search', 'PLS': 'PLS'}
def vlab(v):
    a, e = v.split('-'); return 'PLS' if a == 'PLS' else f'{ALG_LABEL[a]} / {e}'
ENC_COL = {'E1R': '#1f5fa8', 'E1P': '#7a7a7a', 'E2': '#d9822b', 'tree': '#2a9d3a'}

def save(fig, name, outdir=FIG):
    fig.savefig(os.path.join(outdir, name + '.png'), dpi=300, metadata={'Software': None})
    fig.savefig(os.path.join(outdir, name + '.pdf'), metadata={'CreationDate': None, 'Producer': None, 'Creator': None})
    plt.close(fig)

def raw_all():
    R = []
    for k in INST7:
        f = C.OUT_RES + f'raw_{k}.csv'
        if os.path.exists(f): R.append(pd.read_csv(f, dtype={'found_bits': str}))
    R = pd.concat(R, ignore_index=True); R['variant'] = R.alg + '-' + R.enc
    return R

# ---------------------------------------------------------------- 1. HV box plots
def make_hv_box(R, lvl):
    d = R[R.budget_level == lvl][['instance', 'variant', 'seed', 'budget', 'hv_ratio']]
    d.to_csv(FIG + f'fig_r2_hv_box_{lvl}.csv', index=False)

def plot_hv_box(csv, outbase, outdir=FIG):
    d = pd.read_csv(csv)
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 7.4), sharey=True)
    ypos = {v: i for i, v in enumerate(VORDER[::-1])}
    for ax, ik in zip(axs.ravel(), INST7):
        g = d[d.instance == ik]
        if len(g) == 0: continue
        for v, gv in g.groupby('variant'):
            enc = v.split('-')[1]
            ax.boxplot(gv.hv_ratio.to_numpy(), positions=[ypos[v]], vert=False, widths=0.6, showfliers=True,
                       patch_artist=True, boxprops=dict(facecolor=ENC_COL[enc], alpha=0.45, linewidth=0.6),
                       medianprops=dict(color='black', linewidth=1.0), whiskerprops=dict(linewidth=0.6),
                       capprops=dict(linewidth=0.6), flierprops=dict(marker='o', markersize=1.8, alpha=0.5))
        B = int(g.budget.iloc[0])
        ax.text(0.02, 1.01, f'{ik}, {B:,} unique evaluations', transform=ax.transAxes, fontsize=7, ha='left', va='bottom')
        ax.set_xlim(-0.03, 1.05); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(['0', '', '0.5', '', '1'])
        ax.set_ylim(-0.7, len(VORDER) - 0.3)
        ax.axvline(1.0, color='#9a9a9a', linewidth=0.5, linestyle=':')
        ax.set_xlabel('Archive HV ratio (–)')
    axs[0, 0].set_yticks(range(len(VORDER))); axs[0, 0].set_yticklabels([vlab(v) for v in VORDER[::-1]])
    ax = axs[1, 3]; ax.axis('off')
    hs = [Line2D([0], [0], color=ENC_COL[e], linewidth=6, alpha=0.45) for e in ['E1R', 'E1P', 'E2', 'tree']]
    ax.legend(hs, ['E1R: loop genes + repair', 'E1P: loop genes + penalty', 'E2: random keys (Kruskal)', 'PLS: tree moves'],
              loc='center left', handlelength=1.2)
    ax.text(0.0, 0.2, 'Empty rows: variant not run\non that instance (E1P only on\nthe primary instances 33-R0, 69-R0).',
            transform=ax.transAxes, fontsize=7, va='top')
    fig.subplots_adjust(wspace=0.08, hspace=0.25)
    save(fig, outbase, outdir)

# ---------------------------------------------------------------- 2. anytime curves
ANY_V = ['PLS-tree', 'NSGA2-E1R', 'NSGA2-E2', 'MOEAD-E1R', 'MOEAD-E2', 'RS-E1R']
ANY_STYLE = {'PLS-tree': ('#2a9d3a', '-'), 'NSGA2-E1R': ('#1f5fa8', '-'), 'NSGA2-E2': ('#1f5fa8', '--'),
             'MOEAD-E1R': ('#b5179e', '-'), 'MOEAD-E2': ('#b5179e', '--'), 'RS-E1R': ('#6b6b6b', ':')}
def make_anytime():
    rows = []
    for ik in INST7:
        f = C.OUT_RES + f'curves_{ik}.csv.gz'
        if not os.path.exists(f): continue
        c = pd.read_csv(f); c['variant'] = c.alg + '-' + c.enc; c = c[c.variant.isin(ANY_V)]
        g = c.groupby(['variant', 'unique_evals']).hv_ratio
        a = pd.DataFrame({'median_hv': g.median(), 'q25_hv': g.quantile(.25), 'q75_hv': g.quantile(.75), 'n_runs': g.count()}).reset_index()
        a.insert(0, 'instance', ik); rows.append(a)
    pd.concat(rows).to_csv(FIG + 'fig_r2_anytime.csv', index=False)

def plot_anytime(csv, outbase, outdir=FIG):
    d = pd.read_csv(csv)
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.6), sharey=True)
    for ax, ik in zip(axs.ravel(), INST7):
        g = d[d.instance == ik]
        for v in ANY_V:
            gv = g[g.variant == v]
            if len(gv) == 0: continue
            col, ls = ANY_STYLE[v]
            ax.fill_between(gv.unique_evals, gv.q25_hv, gv.q75_hv, color=col, alpha=0.12, linewidth=0)
            ax.plot(gv.unique_evals, gv.median_hv, color=col, linestyle=ls, linewidth=1.0)
        ax.set_xscale('log'); ax.set_ylim(0.3, 1.02)
        ax.text(0.03, 0.03, ik, transform=ax.transAxes, fontsize=7)
        ax.set_xlabel('Unique evaluations')
    for ax in axs[:, 0]: ax.set_ylabel('Archive HV ratio (–)')
    ax = axs[1, 3]; ax.axis('off')
    hs = [Line2D([0], [0], color=ANY_STYLE[v][0], linestyle=ANY_STYLE[v][1], linewidth=1.2) for v in ANY_V]
    ax.legend(hs, [vlab(v) for v in ANY_V] , loc='center left')
    ax.text(0.0, 0.08, 'Lines: median over 30 runs;\nbands: interquartile range.', transform=ax.transAxes, fontsize=7)
    fig.subplots_adjust(wspace=0.08, hspace=0.35)
    save(fig, outbase, outdir)

# ---------------------------------------------------------------- 3. fraction-found heat map
def make_frac(R):
    d = R[R.budget_level == 'large'].groupby(['variant', 'instance']).frac_found.mean().unstack()
    d = d.reindex(index=VORDER, columns=INST7)
    d.to_csv(FIG + 'fig_r2_fraction_found_heatmap.csv')

def plot_frac(csv, outbase, outdir=FIG):
    d = pd.read_csv(csv, index_col=0)
    fig, ax = plt.subplots(figsize=(5.2, 6.2))
    M = d.to_numpy(float)
    im = ax.imshow(np.ma.masked_invalid(M), cmap='viridis', vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.text(j, i, 'n.r.', ha='center', va='center', fontsize=7, color='#6b6b6b')
            else:
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if M[i, j] < 0.6 else 'black')
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(d.columns, rotation=30, ha='right')
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([vlab(v) for v in d.index])
    ax.set_xlabel('Instance (feeder - reliability set[- tri-objective])')
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label('Mean fraction of exact Pareto vectors found (–), large budget')
    for s in ['left', 'bottom']: ax.spines[s].set_visible(False)
    save(fig, outbase, outdir)

# ---------------------------------------------------------------- 4. decoder bias
def make_decoder():
    fb = pd.read_csv(C.OUT_RES + 'decoder_bias_front.csv')
    fd = C.get_feeder('33'); fd69 = C.get_feeder('69')
    fb['loss_kw'] = [ (fd if f == 33 else fd69).df.loss_kw.iloc[c] for f, c in zip(fb.feeder, fb.cfg_id)]
    d = fb[['feeder', 'cfg_id', 'on_fronts', 'loss_kw', 'ratio_E2_to_uniform', 'ratio_E1R_to_uniform',
            'ratio_E1_genotype_to_uniform', 'count_E2_200k', 'count_E1R_200k']]
    d.to_csv(FIG + 'fig_r2_decoder_bias.csv', index=False)

def plot_decoder(csv, outbase, outdir=FIG):
    d = pd.read_csv(csv)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    floor = 1e-2
    for ax, f in zip(axs, [33, 69]):
        g = d[d.feeder == f].sort_values('loss_kw')
        x = g.loss_kw.to_numpy()
        for col, lab, m, c in [('ratio_E2_to_uniform', 'E2 random keys + Kruskal', 'o', ENC_COL['E2']),
                               ('ratio_E1R_to_uniform', 'E1R loop genes + repair', 's', ENC_COL['E1R']),
                               ('ratio_E1_genotype_to_uniform', 'E1 uniform radial genotype', '^', '#6b6b6b')]:
            y = g[col].to_numpy(float); zero = y <= 0
            ax.scatter(x[~zero], y[~zero], s=9, marker=m, color=c, alpha=0.75, linewidths=0, label=lab)
            if zero.any():
                ax.scatter(x[zero], np.full(zero.sum(), floor), s=12, marker=m, facecolors='none', edgecolors=c, linewidths=0.6)
        ax.axhline(1.0, color='black', linewidth=0.6, linestyle='--')
        ax.set_yscale('log'); ax.set_ylim(0.25, 3.0); ax.set_xlabel('Power loss of the Pareto configuration (kW)')
        ax.text(0.02, 0.97, f'{f}-bus: Pareto configurations of all instances', transform=ax.transAxes, fontsize=7, va='top')
    axs[0].set_ylabel('Decode probability / uniform 1/N (–)')
    axs[1].legend(loc='upper right', bbox_to_anchor=(1.0, 0.92), handletextpad=0.3)
    axs[0].text(0.02, 0.06, 'exact probabilities; dashed: uniform 1/N', transform=axs[0].transAxes, fontsize=7)
    fig.subplots_adjust(wspace=0.06)
    save(fig, outbase, outdir)

# ---------------------------------------------------------------- 5. hard points
def make_hard():
    A = pd.read_csv(C.OUT_RES + 'hard_point_attrs.csv'); Rr = pd.read_csv(C.OUT_RES + 'hard_points_find_rates.csv')
    Rr = Rr[Rr.instance.isin(['33-R0', '69-R0'])]
    big = Rr.groupby('instance').budget.max()
    Rr = Rr[Rr.budget == Rr.instance.map(big)]
    Rr['group'] = np.where(Rr.alg == 'PLS', 'PLS', np.where(Rr.alg == 'RS', 'RS-' + Rr.enc, 'MOEAs-' + Rr.enc))
    g = Rr.groupby(['instance', 'vec_id', 'group']).frac_runs_found.mean().unstack().reset_index()
    out = A[A.instance.isin(['33-R0', '69-R0'])][['instance', 'vec_id', 'obj1_loss_kw', 'exch_dist_to_minloss', 'n_nb_on_front',
                                                  'ratio_E2_vector', 'ratio_E1R_vector']].merge(g, on=['instance', 'vec_id'])
    out.to_csv(FIG + 'fig_r2_hard_points.csv', index=False)

HARD_G = [('PLS', '#2a9d3a', 'o', '-'), ('MOEAs-E1R', ENC_COL['E1R'], 's', '-'), ('MOEAs-E1P', ENC_COL['E1P'], 'D', '-'),
          ('MOEAs-E2', ENC_COL['E2'], '^', '--'), ('RS-E1R', '#6b6b6b', 'v', ':')]
def plot_hard(csv, outbase, outdir=FIG):
    d = pd.read_csv(csv)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, ik in zip(axs, ['33-R0', '69-R0']):
        g = d[d.instance == ik].sort_values('obj1_loss_kw')
        for grp, col, m, ls in HARD_G:
            if grp in g:
                ax.plot(g.obj1_loss_kw, g[grp], color=col, marker=m, markersize=3, linestyle=ls, linewidth=0.8, label=grp.replace('MOEAs-', 'six MOEAs / '))
        last, lev = None, 0
        for _, r in g.iterrows():  # stagger labels of points closer than 1.5 kW so that none overlap (review 2026-12-17)
            lev = (lev + 1) % 4 if last is not None and r.obj1_loss_kw - last < 1.5 else 0
            last = r.obj1_loss_kw
            ax.text(r.obj1_loss_kw, 1.03 + 0.04 * lev, str(int(r.exch_dist_to_minloss)), ha='center', fontsize=6, color='#6b6b6b')
        ax.set_ylim(-0.03, 1.2); ax.set_xlabel('Power loss of the Pareto point (kW)')
        ax.text(0.98, 0.05, ik, transform=ax.transAxes, ha='right', fontsize=7)
    axs[0].set_ylabel('Fraction of runs that found the point (–)')
    axs[0].text(0.0, 1.06, 'numbers: branch-exchange distance to the minimum-loss configuration', transform=axs[0].transAxes, fontsize=7)
    axs[1].legend(loc='center left', bbox_to_anchor=(0.02, 0.42), handlelength=2.2)
    fig.subplots_adjust(wspace=0.06)
    save(fig, outbase, outdir)

# ---------------------------------------------------------------- 6. mean ranks across instances
def make_ranks():
    r = pd.read_csv(C.OUT_RES + 'across_instance_ranks.csv'); f = pd.read_csv(C.OUT_RES + 'across_instance_friedman.csv')
    r = r.merge(f[['budget_level', 'nemenyi_cd', 'friedman_p', 'n_instances']], on='budget_level')
    r[['budget_level', 'variant', 'mean_rank', 'nemenyi_cd', 'friedman_p', 'n_instances', 'within_cd_of_best']].to_csv(
        FIG + 'fig_r2_mean_ranks.csv', index=False)

def plot_ranks(csv, outbase, outdir=FIG):
    d = pd.read_csv(csv)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    order = d[d.budget_level == 'large'].sort_values('mean_rank').variant.tolist()
    y = {v: i for i, v in enumerate(order[::-1])}
    for ax, lvl, lab in zip(axs, ['small', 'large'], ['small budget (2k / 5k)', 'large budget (10k / 25k)']):
        g = d[d.budget_level == lvl]
        best = g.mean_rank.min(); cd = g.nemenyi_cd.iloc[0]
        ax.axvspan(best, best + cd, color='#d0d0d0', alpha=0.6, linewidth=0)
        for _, r in g.iterrows():
            enc = r.variant.split('-')[1]
            ax.plot(r.mean_rank, y[r.variant], 'o', color=ENC_COL[enc], markersize=4)
        ax.set_xlabel('Mean rank over 6 instances (lower is better)')
        ax.text(0.0, 1.02, lab.capitalize(), transform=ax.transAxes, ha='left', fontsize=7)
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([vlab(v) for v in order[::-1]])
    fig.subplots_adjust(wspace=0.06)
    save(fig, outbase, outdir)

PLOTS = {'fig_r2_hv_box_small': plot_hv_box, 'fig_r2_hv_box_large': plot_hv_box, 'fig_r2_anytime': plot_anytime,
         'fig_r2_fraction_found_heatmap': plot_frac, 'fig_r2_decoder_bias': plot_decoder, 'fig_r2_hard_points': plot_hard,
         'fig_r2_mean_ranks': plot_ranks}

def verify():
    from PIL import Image
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for name, fn in PLOTS.items():
            fn(FIG + name + '.csv', name, td)
            a = np.asarray(Image.open(FIG + name + '.png')); b = np.asarray(Image.open(os.path.join(td, name + '.png')))
            same = a.shape == b.shape and np.array_equal(a, b)
            rows.append(dict(figure=name, csv=name + '.csv', png_identical_after_regeneration=bool(same),
                             n_pixels_differing=int((a != b).any(-1).sum()) if a.shape == b.shape else -1,
                             pdf_exists=os.path.exists(FIG + name + '.pdf')))
    pd.DataFrame(rows).to_csv(C.OUT_RES + 'figure_regeneration_check.csv', index=False)
    print(pd.DataFrame(rows).to_string())

if __name__ == '__main__':
    if '--verify' in sys.argv:
        verify(); sys.exit()
    R = raw_all()
    make_hv_box(R, 'small'); make_hv_box(R, 'large'); make_anytime(); make_frac(R)
    make_decoder(); make_hard(); make_ranks()
    for name, fn in PLOTS.items():
        fn(FIG + name + '.csv', name); print('wrote', name, flush=True)
