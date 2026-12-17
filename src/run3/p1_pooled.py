"""Run 3, P1 analysis: pooled (empirical) reference fronts vs the exact front.
For every instance x checkpoint budget, from the P1 run logs:
  per run: archive = all feasible configurations evaluated within the first B unique evaluations; its
           non-dominated objective vectors.
  reference types:
    exact        exact Pareto front (ground truth)
    pooled_all   non-dominated union of the archives of ALL runs of ALL variants (usual empirical reference)
    pooled_moea  same, MOEA variants only (a study that compares MOEAs without PLS/RS)
    subset_k3/k5 simulated studies: N_SUB random subsets of 3 or 5 variants; the reference is the union of
                 the subset's runs, rankings are computed within the subset
  indicators vs a reference R: normalisation by R's ideal and nadir (as in run 2 for the exact front),
           HV ratio (reference point 1.1), IGD+.
  ranking: Friedman mean ranks of per-run HV ratio over the seeds (run-2 primary analysis), Kendall tau-b
           between the mean-rank vectors under the exact and the pooled reference, best variant, and the set
           of variants significantly worse than the best (Wilcoxon + Holm, alpha 0.05).
Pre-declared decision rule (RUN3_DESIGN.md, P1): a cell 'changes' if tau_b < 0.80, or the best-ranked variant
differs, or >= 1 Holm decision vs the best flips.
Outputs: p1_reference_sets.csv, p1_ranking_exact_vs_pooled.csv, p1_subset_studies.csv,
p1_subset_studies_summary.csv, p1_run_metrics_pooled.csv, gate_G2_exact_metrics.csv"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C
C2 = C.C2
import r5_stats as S5     # run-2 helpers (a12, holm, wil), imported unchanged

N_SUB = 20 if C.SMOKE else 200
RNG_SEED = 31

def nd_vectors(F):
    if len(F) == 0: return np.zeros((0, F.shape[1] if F.ndim == 2 else 2))
    U, inv, nd = C.nondominated_unique(F); return U[nd]

def indicators(A, R):
    """HV ratio and IGD+ of set A w.r.t. reference set R (normalised by R's ideal/nadir)."""
    lo = R.min(0); rng = R.max(0) - lo; rng[rng <= 0] = 1.0
    An = (A - lo) / rng; Rn = (R - lo) / rng
    hvR = C2.hv(Rn)
    hvr = C2.hv(An) / hvR if hvR > 0 else float(len(A) and np.all(np.any(np.all(An[:, None] <= Rn[None], 2), 0)))
    if len(A) == 0: return 0.0, np.inf
    d = np.maximum(An[None, :, :] - Rn[:, None, :], 0.0)
    return hvr, float(np.sqrt((d ** 2).sum(2)).min(1).mean())

def friedman_ranks(W):
    X = W.to_numpy(); Rk = stats.rankdata(-X, axis=1); return pd.Series(Rk.mean(0), index=W.columns)

def worse_set(W, mr):
    best = mr.idxmin(); out = set()
    others = [v for v in W.columns if v != best]
    if not others: return best, out
    p = np.array([S5.wil(W[best], W[v]) for v in others]); pa = S5.holm(p)
    for v, q in zip(others, pa):
        if q < 0.05: out.add(v)
    return best, out

def compare(W_ex, W_po):
    mr_e = friedman_ranks(W_ex); mr_p = friedman_ranks(W_po)
    tau = stats.kendalltau(mr_e.values, mr_p.values, variant='b').statistic if len(mr_e) > 2 else np.nan
    be, se = worse_set(W_ex, mr_e); bp, sp = worse_set(W_po, mr_p)
    tie_e = set(mr_e.index[np.isclose(mr_e, mr_e.min())]); tie_p = set(mr_p.index[np.isclose(mr_p, mr_p.min())])
    return dict(kendall_tau_b=tau, best_exact='|'.join(sorted(tie_e)), best_pooled='|'.join(sorted(tie_p)),
                best_changed=bool(tie_e != tie_p), n_holm_flips=len(se ^ sp),
                max_abs_rank_change=float(np.max(np.abs(mr_e - mr_p))),
                n_variants_rank_changed=int(np.sum(np.abs(mr_e - mr_p) > 1e-9)))

def main():
    P = pd.read_csv(C.RES + 'p1_raw.csv', dtype={'found_bits': str})
    runs = P[['part', 'instance', 'alg', 'enc', 'setting', 'seed', 'cap_mode', 'variant']].drop_duplicates()
    rng = np.random.default_rng(RNG_SEED)
    out_sets, out_rank, out_sub, out_run, g2 = [], [], [], [], []
    for ik, gr in runs.groupby('instance'):
        inst = C2.get_inst(ik); cks = C.checkpoints(inst.spec['feeder']); PF = inst.PF
        ND = {}                               # (variant, seed, B) -> ND vectors of the archive
        for r in gr.itertuples():
            t = (r.part, r.instance, r.alg, r.enc, r.setting, int(r.seed), r.cap_mode)
            log = C.load_art(t)['log']
            for B in cks:
                c = log[:B]; c = c[(c >= 0)]; c = c[inst.fd.feas[c]]
                ND[(r.variant, int(r.seed), B)] = nd_vectors(inst.F[c]) if len(c) else np.zeros((0, inst.k))
        variants = sorted(gr.variant.unique()); seeds = sorted(gr.seed.unique()); moeas = [v for v in variants if v.split('-')[0] in C.MOEAS]
        for B in cks:
            def pooled(vs):
                S = [ND[(v, s, B)] for v in vs for s in seeds if len(ND[(v, s, B)])]
                return nd_vectors(np.vstack(S)) if S else np.zeros((0, inst.k))
            refs = {'exact': PF, 'pooled_all': pooled(variants), 'pooled_moea': pooled(moeas)}
            exset = set(map(tuple, PF))
            for name, R in refs.items():
                inside = sum(tuple(x) in exset for x in R)
                out_sets.append(dict(instance=ik, budget=B, reference=name, n_ref_vectors=len(R), n_exact_vectors=len(PF),
                                     n_ref_vectors_on_exact_front=inside, n_ref_vectors_not_exact=len(R) - inside,
                                     ref_equals_exact=bool(inside == len(PF) and len(R) == len(PF))))
            M = {}
            for name, R in refs.items():
                for v in variants:
                    for s in seeds:
                        h, ig = indicators(ND[(v, s, B)], R); M[(name, v, s)] = h
                        out_run.append(dict(instance=ik, budget=B, reference=name, variant=v, seed=s, hv_ratio=h, igd_plus=ig))
            # gate G2: exact-reference HV ratio recomputed here = value stored by the run
            for r in gr.itertuples():
                stored = P[(P.instance == ik) & (P.variant == r.variant) & (P.seed == r.seed) & (P.budget == B)].hv_ratio
                if len(stored): g2.append(dict(instance=ik, budget=B, variant=r.variant, seed=r.seed,
                                               abs_diff=abs(float(stored.iloc[0]) - M[('exact', r.variant, int(r.seed))])))
            Wd = {name: pd.DataFrame({v: [M[(name, v, s)] for s in seeds] for v in variants}, index=seeds) for name in refs}
            for name in ('pooled_all', 'pooled_moea'):
                vs = variants if name == 'pooled_all' else moeas
                d = compare(Wd['exact'][vs], Wd[name][vs])
                bias = (Wd[name][vs] - Wd['exact'][vs]).to_numpy()
                out_rank.append(dict(instance=ik, budget=B, reference=name, k_variants=len(vs), **d,
                                     mean_hv_bias=float(bias.mean()), max_abs_hv_bias=float(np.abs(bias).max())))
            for k in (3, 5):
                if len(variants) <= k: continue
                for j in range(N_SUB):
                    vs = list(rng.choice(variants, k, replace=False)); R = pooled(vs)
                    if len(R) == 0: continue
                    Wp = pd.DataFrame({v: [indicators(ND[(v, s, B)], R)[0] for s in seeds] for v in vs}, index=seeds)
                    d = compare(Wd['exact'][vs], Wp)
                    inside = sum(tuple(x) in exset for x in R)
                    out_sub.append(dict(instance=ik, budget=B, k=k, draw=j, variants='|'.join(vs), n_ref_vectors=len(R),
                                        ref_missing_exact_vectors=len(PF) - inside, ref_has_non_exact_vectors=len(R) - inside,
                                        **d, changed=bool((d['kendall_tau_b'] < 0.80) or d['best_changed'] or d['n_holm_flips'] > 0)))
        print(ik, 'done', flush=True)
    rk = pd.DataFrame(out_rank)
    rk['changed'] = (rk.kendall_tau_b < 0.80) | rk.best_changed | (rk.n_holm_flips > 0)
    C.write_csv(pd.DataFrame(out_sets), 'p1_reference_sets.csv')
    C.write_csv(rk, 'p1_ranking_exact_vs_pooled.csv')
    C.write_csv(pd.DataFrame(out_run), 'p1_run_metrics_pooled.csv')
    S = pd.DataFrame(out_sub); C.write_csv(S, 'p1_subset_studies.csv')
    if len(S):
        Ssum = S.groupby(['instance', 'budget', 'k']).agg(n_studies=('draw', 'count'),
                share_ref_missing_exact=('ref_missing_exact_vectors', lambda x: float((x > 0).mean())),
                share_changed=('changed', 'mean'), share_best_changed=('best_changed', 'mean'),
                median_tau=('kendall_tau_b', 'median'), share_tau_below_080=('kendall_tau_b', lambda x: float((x < 0.8).mean()))).reset_index()
        C.write_csv(Ssum, 'p1_subset_studies_summary.csv'); print(Ssum.to_string())
    G = pd.DataFrame(g2); C.write_csv(G, 'gate_G2_exact_metrics.csv')
    print('G2 max |exact HV ratio recomputed - stored|:', G.abs_diff.max() if len(G) else 'n/a')
    print(rk.to_string())

if __name__ == '__main__':
    main()
