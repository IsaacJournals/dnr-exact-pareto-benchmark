"""Run 3, P4: tuning on held-out instances with an equal grid, then the main comparison re-run.
P4 tuning (cross-feeder two-fold): settings for the 69-bus test instances are tuned on 33-R1, settings for the
33-bus test instances on 69-R1, so no test instance is ever tested with settings tuned on its own feeder.
Grid TUNE_GRID (identical for all six MOEAs, 8 settings): population {50, 100} x (SBX eta, PM eta) {(15,20), (5,5)}
x per-gene mutation probability {1/n, 3/n}; objective scaling by the base case on; MOEA/D neighbourhood 20.
Encodings E1R and E2 (the 15 variants common to all instances; E1P not tuned). Tuning seeds 100-109.
Selection: highest mean fraction of exact vectors found at the small budget; ties -> mean fraction at the large
budget, then mean archive HV ratio at the small budget, then grid order.
P4T test: 6 MOEAs x {E1R, E2} x 7 instances x seeds 0-29 with the fold's settings, cap x5; RS and PLS from P1.
P4B 2x2(x3) ablation on 33-R0 and 69-R0: tuning level {S1 run-1 setting, S2 scaling only, S3 scaling+eta 5}
x accounting {unique (as run), raw (prefix of the same run's look-up sequence up to B raw look-ups)}; the run-2
choice is taken from P1, the other levels are run here.
Usage: python p4_tuning.py nproc"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C
C2 = C.C2

FOLD_TUNE = {'33': '69-R1', '69': '33-R1'}         # test feeder -> tuning instance
ALGS = ['NSGA2', 'MOEAD'] if C.SMOKE else C.MOEAS
ENCS = ['E1R', 'E2']

def tune_tasks():
    return [('P4tune', ti, a, e, st, s, 'x5') for ti in sorted(set(FOLD_TUNE.values())) for a in ALGS for e in ENCS
            for st in C.TUNE_GRID for s in C.TUNE_SEEDS]

def choose(T):
    bs = {ik: C.BUDGETS[C.INSTANCES[ik]['feeder']] for ik in T.instance.unique()}
    T = T.copy(); T['lvl'] = [('s' if b == bs[i][0] else ('l' if b == bs[i][1] else 'x')) for i, b in zip(T.instance, T.budget)]
    s = T[T.lvl == 's'].groupby(['instance', 'alg', 'enc', 'setting']).agg(ff_s=('frac_found', 'mean'), hv_s=('hv_ratio', 'mean'), n=('seed', 'count'))
    l = T[T.lvl == 'l'].groupby(['instance', 'alg', 'enc', 'setting']).agg(ff_l=('frac_found', 'mean'))
    S = s.join(l).reset_index(); S['order'] = S.setting.map({k: i for i, k in enumerate(C.TUNE_GRID)})
    ch = []
    for (ik, a, e), g in S.groupby(['instance', 'alg', 'enc']):
        g = g.assign(r=list(zip(-g.ff_s.round(12), -g.ff_l.round(12), -g.hv_s.round(12), g.order))).sort_values('r')
        b = g.iloc[0]
        ch.append(dict(tuning_instance=ik, alg=a, enc=e, chosen_setting=b.setting, ff_small_mean=b.ff_s, ff_large_mean=b.ff_l,
                       hv_small_mean=b.hv_s, n_settings=len(g), ff_small_sd_over_settings=g.ff_s.std()))
    return S.drop(columns='order'), pd.DataFrame(ch)

def test_tasks(ch):
    st = {(r.tuning_instance, r.alg, r.enc): r.chosen_setting for r in ch.itertuples()}
    insts = ['33-R0', '69-R0'] if C.SMOKE else C.ALL7
    return [('P4T', ik, a, e, st[(FOLD_TUNE[C.INSTANCES[ik]['feeder']], a, e)], s, 'x5')
            for ik in insts for a in ALGS for e in ENCS for s in C.SEEDS]

def ablation_tasks():
    st2 = C.run2_settings(); T = []
    insts = ['33-R0'] if C.SMOKE else ['33-R0', '69-R0']
    encs = ['E1R', 'E2'] if C.SMOKE else C2.ENCS
    algs = ['NSGA2'] if C.SMOKE else C.MOEAS
    for ik in insts:
        for a in algs:
            for e in encs:
                for lvl in ('S1', 'S2', 'S3'):
                    if lvl != st2[(a, e)]:
                        T += [('P4B', ik, a, e, lvl, s, 'x5') for s in C.SEEDS]
    return T

def raw_prefix_metrics(t, B):
    """archive metrics when the budget is counted in RAW look-ups (prefix of the same run)."""
    inst = C2.get_inst(t[1]); z = C.load_art(t)
    c = z['log'][z['raw_at'] <= B]
    m = C2.set_metrics(inst, c)
    return dict(hv_ratio=m['hv_ratio'], frac_found=m['frac_found'], n_unique_in_prefix=int(len(c)),
                prefix_complete=bool(z['raw_at'][-1] >= B or len(z['log']) == 0))

def ablation_analysis(PB):
    P1 = pd.read_csv(C.RES + 'p1_raw.csv', dtype={'found_bits': str})
    insts = PB.instance.unique()
    st2 = C.run2_settings()
    base = P1[P1.instance.isin(insts)].copy()
    base['setting'] = [st2.get((a, e), '-') if a in C.MOEAS else '-' for a, e in zip(base.alg, base.enc)]
    D = pd.concat([base, PB], ignore_index=True)
    D = D[D.budget_level.isin(['small', 'large'])]
    rows = []
    for r in D.itertuples():
        t = (r.part, r.instance, r.alg, r.enc, r.setting, int(r.seed), r.cap_mode)
        u = dict(hv_ratio=r.hv_ratio, frac_found=r.frac_found)
        w = raw_prefix_metrics(t, int(r.budget))
        levels = ['S1', 'S2', 'S3'] if r.alg in C.MOEAS else ['S1', 'S2', 'S3']     # RS/PLS: no parameters, same runs in every level
        for lvl in levels:
            if r.alg in C.MOEAS and r.setting != lvl: continue
            rows.append(dict(instance=r.instance, budget=r.budget, budget_level=r.budget_level, variant=f'{r.alg}-{r.enc}',
                             seed=r.seed, tuning=lvl, accounting='unique', **u))
            rows.append(dict(instance=r.instance, budget=r.budget, budget_level=r.budget_level, variant=f'{r.alg}-{r.enc}',
                             seed=r.seed, tuning=lvl, accounting='raw', hv_ratio=w['hv_ratio'], frac_found=w['frac_found']))
    X = pd.DataFrame(rows)
    out = []
    for (ik, B, tu, ac), g in X.groupby(['instance', 'budget', 'tuning', 'accounting']):
        W = g.pivot_table(index='seed', columns='variant', values='hv_ratio').dropna(axis=1)
        if W.shape[1] < 3: continue
        mr = pd.Series(stats.rankdata(-W.to_numpy(), axis=1).mean(0), index=W.columns)
        for v in W.columns:
            gg = g[g.variant == v]
            out.append(dict(instance=ik, budget=B, tuning=tu, accounting=ac, variant=v, mean_rank=mr[v],
                            hv_median=gg.hv_ratio.median(), frac_mean=gg.frac_found.mean(),
                            full=int((gg.frac_found >= 1 - 1e-12).sum()), n=len(gg),
                            n_runs_at_0982033=int((np.abs(gg.hv_ratio - 0.982033) < 5e-7).sum())))
    O = pd.DataFrame(out)
    summ = []
    for (ik, B), g in O.groupby(['instance', 'budget']):
        ref = g[(g.tuning == 'S3') & (g.accounting == 'unique')].set_index('variant').mean_rank
        for (tu, ac), h in g.groupby(['tuning', 'accounting']):
            h = h.set_index('variant'); com = ref.index.intersection(h.index)
            summ.append(dict(instance=ik, budget=B, tuning=tu, accounting=ac,
                             spearman_vs_S3_unique=stats.spearmanr(ref[com], h.mean_rank[com]).statistic if len(com) > 2 else np.nan,
                             pls_rank=h.mean_rank.get('PLS-tree', np.nan), plateau_runs=int(h.n_runs_at_0982033.sum())))
    return O, pd.DataFrame(summ)

def test_analysis(PT):
    P1 = pd.read_csv(C.RES + 'p1_raw.csv', dtype={'found_bits': str})
    rows = []
    for (ik, B), g in PT.groupby(['instance', 'budget']):
        p1 = P1[(P1.instance == ik) & (P1.budget == B)]
        new = pd.concat([g, p1[~p1.alg.isin(C.MOEAS)]]); old = p1[p1.enc.isin(ENCS + ['tree']) & p1.variant.isin(new.variant.unique())]
        mr = {}
        for name, D in (('run2_tuning', old), ('heldout_tuning', new)):
            W = D.pivot_table(index='seed', columns='variant', values='hv_ratio').dropna(axis=1)
            mr[name] = pd.Series(stats.rankdata(-W.to_numpy(), axis=1).mean(0), index=W.columns)
        com = mr['run2_tuning'].index.intersection(mr['heldout_tuning'].index)
        A = new.groupby('variant').agg(frac=('frac_found', 'mean'), full=('frac_found', lambda x: int((x >= 1 - 1e-12).sum())))
        enc_signs = [np.sign(A.frac.get(f'{a}-E1R', np.nan) - A.frac.get(f'{a}-E2', np.nan)) for a in ALGS]
        rows.append(dict(instance=ik, budget=B, k=len(com),
                         kendall_tau_b=stats.kendalltau(mr['run2_tuning'][com], mr['heldout_tuning'][com], variant='b').statistic if len(com) > 2 else np.nan,
                         best_run2_tuning=mr['run2_tuning'].idxmin(), best_heldout=mr['heldout_tuning'].idxmin(),
                         pls_rank_run2_tuning=mr['run2_tuning'].get('PLS-tree', np.nan), pls_rank_heldout=mr['heldout_tuning'].get('PLS-tree', np.nan),
                         n_moea_E1R_gt_E2=int(np.nansum(np.array(enc_signs) > 0)), n_moea_compared=len(ALGS)))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    T = C.run_tasks('P4tune', tune_tasks(), nproc); C.write_csv(T, 'p4_tuning_raw.csv')
    S, ch = choose(T); C.write_csv(S, 'p4_tuning_summary.csv'); C.write_csv(ch, 'p4_tuning_choice.csv'); print(ch.to_string())
    PT = C.run_tasks('P4T', test_tasks(ch), nproc); C.write_csv(PT, 'p4_test_raw.csv')
    R = test_analysis(PT); C.write_csv(R, 'p4_test_vs_run2_tuning.csv'); print(R.to_string())
    if os.environ.get('RUN3_P4B', '1') != '1':      # tier B switch
        sys.exit(0)
    PB = C.run_tasks('P4B', ablation_tasks(), nproc); C.write_csv(PB, 'p4b_ablation_raw.csv')
    O, Sm = ablation_analysis(PB); C.write_csv(O, 'p4b_ablation_ranks.csv'); C.write_csv(Sm, 'p4b_ablation_summary.csv'); print(Sm.to_string())
