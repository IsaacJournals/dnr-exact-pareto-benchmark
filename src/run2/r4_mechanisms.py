"""Run 2, step 4: mechanism analyses (look-up based, no optimisation runs).
(a) decoder bias: 200,000 uniform random-key vectors per feeder decoded by Kruskal (E2) and 200,000
    uniform loop genotypes repaired exactly as in the benchmark (E1R); probability mass of every
    exact Pareto configuration vs uniform 1/N. A high-resolution E2 estimate for each Pareto
    configuration uses the cycle property (a spanning tree T is the Kruskal tree iff every open
    branch has a larger key than every closed branch on its fundamental cycle in T), 2,000,000
    samples per feeder. Exact uniform-genotype multiplicity of the E1 encoding is also reported.
(b) hard points: per instance, exact front vector x variant fraction of runs (archive, both budgets)
    that found it, plus branch-exchange distance to the minimum-loss configuration(s), neighbourhood
    statistics and decode probabilities.
(c) the run-1 plateau at HV ratio 0.982033 (69-bus, F2E-R0).
Outputs in results/run2/: decoder_bias_front.csv, decoder_bias_summary.csv, decoder_bias_all_configs_{33,69}.csv.gz,
hard_point_attrs.csv, hard_points_find_rates.csv, plateau_0982033.csv, plateau_0982033.json."""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C
from pareto import nondominated_mask_small

N_SAMPLE = 200_000; N_MC = 2_000_000; SEED = 2026

def cp_ci(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi

def sample_e2(fd, n, seed):
    rng = np.random.default_rng(seed); cnt = np.zeros(fd.N, np.int64)
    for _ in range(n):
        cnt[fd.kruskal_cfg(rng.random(fd.L))] += 1
    return cnt

def sample_e1r(fd, n, seed):
    """uniform loop genes + the benchmark's repair (LoopRepair logic, same rng scheme)."""
    rng = np.random.default_rng(seed); rep = np.random.default_rng(10_000 + seed)
    cnt = np.zeros(fd.N, np.int64)
    X = rng.integers(0, fd.sizes, size=(n, fd.m))
    for x in X:
        t = 0
        while fd.e1_cfg[fd.e1_index(x[None])[0]] < 0:
            t += 1
            if t <= 50:
                j = rep.integers(fd.m); x[j] = rep.integers(fd.sizes[j])
            else:
                x[:] = rep.integers(0, fd.sizes)
        cnt[fd.e1_cfg[fd.e1_index(x[None])[0]]] += 1
    return cnt

def tree_paths(fd, cfg):
    """for each open branch of cfg: indices of closed branches on its fundamental cycle."""
    opens = fd.opens[cfg].tolist(); oset = set(opens); adj = {v: [] for v in fd.nodes}
    for k in range(fd.L):
        if k not in oset:
            adj[fd.fb[k]].append((fd.tb[k], k)); adj[fd.tb[k]].append((fd.fb[k], k))
    par = {fd.S0: (None, None)}; order = [fd.S0]; depth = {fd.S0: 0}
    for u in order:
        for v, k in adj[u]:
            if v not in par: par[v] = (u, k); depth[v] = depth[u] + 1; order.append(v)
    out = []
    for e in opens:
        a, b = fd.fb[e], fd.tb[e]; cyc = []
        while a != b:
            if depth[a] >= depth[b]: cyc.append(par[a][1]); a = par[a][0]
            else: cyc.append(par[b][1]); b = par[b][0]
        out.append((e, np.array(cyc)))
    return out

def mc_e2(fd, cfgs, n, seed, chunk=200_000):
    rng = np.random.default_rng(seed); hits = np.zeros(len(cfgs), np.int64)
    P = [tree_paths(fd, c) for c in cfgs]
    done = 0
    while done < n:
        b = min(chunk, n - done); K = rng.random((b, fd.L), dtype=np.float32)
        for i, paths in enumerate(P):
            ok = np.ones(b, bool)
            for e, cyc in paths:
                ok &= K[:, e] > K[:, cyc].max(1)
            hits[i] += ok.sum()
        done += b
    return hits

def plateau_subsets(I, n_found_list, target=0.982033):
    """All sets of exact vectors whose removal leaves HV ratio == target (6 d.p.), for the n_found values
    of the plateau runs (archive = exactly the found exact vectors, since a non-front point cannot raise
    the HV ratio above that of the found front points unless... checked by the match itself)."""
    from itertools import combinations
    n = len(I.PF); out = []
    for nf in n_found_list:
        for rem in combinations(range(n), n - nf):
            keep = np.ones(n, bool); keep[list(rem)] = False
            if round(C.hv(I.PFn[keep]) / I.hv_exact, 6) == target:
                out.append(dict(n_found=nf, missing_vec_ids=list(rem),
                                missing_loss_kw=[round(float(I.PF[j, 0]), 3) for j in rem],
                                missing_ENS=[round(float(I.PF[j, 1]), 1) for j in rem]))
    return out

def rerun_run1_plateau(I, plat, max_runs=6):
    """Re-execute (deterministically, with the unchanged run-1 code src/s3_benchmark.py) one run-1 plateau
    run per MOEA at the large budget and report which exact vectors its archive is missing."""
    import s3_benchmark as S1
    P = plat[plat.budget == 25000].sort_values(['alg', 'enc', 'seed']).groupby('alg').head(1).head(max_runs)
    out = []
    for r in P.itertuples():
        inst = S1.get_inst('69'); lg = S1.Logger(inst, 25000)
        if r.alg == 'RS': continue
        a = S1.make_alg(r.alg, r.enc, inst, lg, int(r.seed))
        S1.minimize(S1.DNRProblem(inst, r.enc, lg), a, ('n_eval', 25000), seed=int(r.seed), verbose=False, copy_algorithm=False)
        res, _ = S1.metrics_from_log(inst, lg.log[:25000], (5000, 25000))
        lg_ = np.asarray(lg.log[:25000]); cf = np.unique(lg_[lg_ >= 0])
        fv = set(int(I.vec_id[c]) for c in cf if I.vec_id[c] >= 0)
        miss = [j for j in range(len(I.PF)) if j not in fv]
        out.append(dict(alg=r.alg, enc=r.enc, seed=int(r.seed), hv_ratio_rerun=round(float(res[25000]['hv_ratio']), 6),
                        hv_ratio_run1_file=round(float(r.hv_ratio), 6), missing_vec_ids=miss))
    return out

def run2_plateau(I):
    """run-2 runs (69-R0) stuck at HV ratio 0.982033: which exact vectors are missing."""
    f = C.OUT_RES + 'raw_69-R0.csv'
    if not os.path.exists(f): return 'raw_69-R0.csv not available'
    R = pd.read_csv(f, dtype={'found_bits': str}); R['variant'] = R.alg + '-' + R.enc
    P = R[np.round(R.hv_ratio, 6) == 0.982033]
    miss = {}
    for b in P.found_bits:
        b = b.zfill(len(I.PF)); key = '|'.join(str(j) for j, ch in enumerate(b) if ch == '0'); miss[key] = miss.get(key, 0) + 1
    return dict(n_runs=int(len(P)), n_runs_by_budget=P.groupby('budget').size().to_dict(),
                n_runs_by_variant_large=P[P.budget_level == 'large'].groupby('variant').size().to_dict(),
                missing_vec_ids_counts=miss, n_runs_total=int(len(R)))

def exact_e2_prob(fd, cfg):
    """Exact probability that i.i.d. U(0,1) random keys decode (Kruskal) to configuration cfg.
    Cycle property: cfg is the decoded tree iff every open branch e has a larger key than every closed
    branch on its fundamental cycle. Given the open keys u, a closed branch c must satisfy
    k_c < min{u_e : c on cycle(e)}, so P = E_u[prod_c min_{e: c in cyc(e)} u_e]; integrating over each
    ordering of the m open keys gives a sum of simplex integrals of monomials (exact rational)."""
    from itertools import permutations
    from fractions import Fraction
    paths = tree_paths(fd, cfg); m = len(paths)
    memb = {}
    for i, (e, cyc) in enumerate(paths):
        for c in cyc.tolist(): memb.setdefault(c, set()).add(i)
    S = list(memb.values()); tot = Fraction(0)
    for perm in permutations(range(m)):
        pos = {i: j for j, i in enumerate(perm)}; a = [0] * m
        for st in S: a[min(pos[i] for i in st)] += 1
        coef = Fraction(1); e = 0
        for j in range(m):
            e += a[j] + 1; coef /= e
        tot += coef
    return tot

def exact_e1r_dist(fd):
    """Exact distribution over configurations of E1R decoding (uniform loop genotype + the benchmark's
    repair: up to 50 single-gene uniform resamples, then whole-vector resampling until radial, which is
    uniform over radial genotypes)."""
    shape = tuple(int(s) for s in fd.sizes); G = int(np.prod(shape))
    rad = (fd.e1_cfg >= 0).reshape(shape); m = len(shape)
    p = np.full(shape, 1.0 / G); absorbed = p * rad; q = p * (~rad)
    for t in range(50):
        q2 = np.zeros(shape)
        for j in range(m): q2 += np.broadcast_to(q.mean(axis=j, keepdims=True), shape) / m
        absorbed += q2 * rad; q = q2 * (~rad)
    absorbed += q.sum() * rad / rad.sum()
    w = absorbed.ravel(); ok = fd.e1_cfg >= 0
    return np.bincount(fd.e1_cfg[ok], weights=w[ok], minlength=fd.N), float(absorbed.sum())

def exchange_distance(fd, c1, c2):
    return len(set(fd.opens[c1].tolist()) - set(fd.opens[c2].tolist()))

if __name__ == '__main__':
    t0 = time.time()
    insts = list(C.INSTANCES.keys())
    # ---------------------------------------------------------------- (a) decoder bias
    front_rows = []; summ = []
    for fdn in ['33', '69']:
        fd = C.get_feeder(fdn); Nn = fd.N; uni = 1.0 / Nn
        ce2 = sample_e2(fd, N_SAMPLE, SEED); ce1 = sample_e1r(fd, N_SAMPLE, SEED + 1)
        mult = np.bincount(fd.e1_cfg[fd.e1_cfg >= 0], minlength=Nn)          # E1 genotypes per configuration
        p_e1_exact = mult / mult.sum()
        pd.DataFrame(dict(cfg_id=np.arange(Nn), feasible=fd.feas, count_E2=ce2, count_E1R=ce1, e1_genotype_multiplicity=mult)
                     ).to_csv(C.OUT_RES + f'decoder_bias_all_configs_{fdn}.csv.gz', index=False)
        fcfg = sorted(set(int(c) for k in insts if C.INSTANCES[k]['feeder'] == fdn for c in C.get_inst(k).front_cfgs))
        hits = mc_e2(fd, fcfg, N_MC, SEED + 2) if fdn == '33' else np.full(len(fcfg), -1)   # MC only as a check of the exact formula
        pe2 = {c: float(exact_e2_prob(fd, c)) for c in fcfg}
        pe1r, tot1 = exact_e1r_dist(fd); assert abs(tot1 - 1) < 1e-9
        # consistency: MC vs Kruskal sampling on the summed front mass
        for c, h in zip(fcfg, hits):
            lo, hi = cp_ci(int(h), N_MC) if h >= 0 else (np.nan, np.nan)
            on = [k for k in insts if C.INSTANCES[k]['feeder'] == fdn and c in set(C.get_inst(k).front_cfgs)]
            front_rows.append(dict(feeder=fdn, cfg_id=c, open_1based=str((fd.opens[c] + 1).tolist()), on_fronts='|'.join(on),
                                   p_uniform=uni, count_E2_200k=int(ce2[c]), p_E2_200k=ce2[c] / N_SAMPLE,
                                   hits_E2_mc=int(h) if h >= 0 else np.nan, p_E2_mc=h / N_MC if h >= 0 else np.nan,
                                   p_E2_mc_ci_lo=lo, p_E2_mc_ci_hi=hi,
                                   p_E2_exact=pe2[c], ratio_E2_to_uniform=pe2[c] / uni,
                                   mc_within_ci=bool(lo <= pe2[c] <= hi) if h >= 0 else np.nan,
                                   count_E1R_200k=int(ce1[c]), p_E1R_200k=ce1[c] / N_SAMPLE, ratio_E1R_200k_to_uniform=(ce1[c] / N_SAMPLE) / uni,
                                   p_E1R_exact=pe1r[c], ratio_E1R_to_uniform=pe1r[c] / uni,
                                   e1_genotype_multiplicity=int(mult[c]), p_E1_uniform_radial_genotype=p_e1_exact[c],
                                   ratio_E1_genotype_to_uniform=p_e1_exact[c] / uni))
        fr = pd.DataFrame([r for r in front_rows if r['feeder'] == fdn])
        for enc, cnt, pcol in [('E2', ce2, 'ratio_E2_to_uniform'), ('E1R', ce1, 'ratio_E1R_to_uniform')]:
            p = cnt / N_SAMPLE
            srt = np.sort(p)[::-1]; cum = np.cumsum(srt)
            summ.append(dict(feeder=fdn, encoding=enc, n_configs=Nn, n_samples=N_SAMPLE, uniform_p=uni,
                             frac_configs_never_sampled=float((cnt == 0).mean()),
                             expected_frac_never_sampled_if_uniform=float(np.exp(-N_SAMPLE / Nn)),
                             max_p=float(p.max()), max_ratio_to_uniform=float(p.max() / uni),
                             share_top1pct_configs=float(cum[int(np.ceil(0.01 * Nn)) - 1]),
                             gini=float(1 - 2 * np.sum(np.cumsum(np.sort(p)) / p.sum()) / Nn + 1 / Nn),
                             feasible_share=float(p[fd.feas].sum()),
                             front_configs=len(fr), front_min_ratio=float(fr[pcol].min()), front_median_ratio=float(fr[pcol].median()),
                             front_max_ratio=float(fr[pcol].max()),
                             front_configs_ratio_below_0_1=int((fr[pcol] < 0.1).sum()),
                             front_configs_zero_in_200k=int((cnt[fcfg] == 0).sum()),
                             front_mass_200k=float(cnt[fcfg].sum() / N_SAMPLE),
                             front_mass_exact=float(fr['p_E2_exact' if enc == 'E2' else 'p_E1R_exact'].sum()),
                             front_mass_uniform=len(fcfg) / Nn,
                             front_mass_ratio_exact_to_uniform=float(fr['p_E2_exact' if enc == 'E2' else 'p_E1R_exact'].sum()) / (len(fcfg) / Nn),
                             exact_vs_200k_spearman_front=float(stats.spearmanr(fr['p_E2_exact' if enc == 'E2' else 'p_E1R_exact'], cnt[fcfg]).correlation),
                             mc_2M_within_95ci_of_exact=(int(fr.mc_within_ci.sum()) if enc == 'E2' and fdn == '33' else np.nan),
                             feasible_mass_exact_E1R=float(pe1r[fd.feas].sum()) if enc == 'E1R' else np.nan,
                             max_ratio_exact_E1R=float(pe1r.max() / uni) if enc == 'E1R' else np.nan,
                             gini_exact_E1R=float(1 - 2 * np.sum(np.cumsum(np.sort(pe1r)) / pe1r.sum()) / Nn + 1 / Nn) if enc == 'E1R' else np.nan))
        print(fdn, 'decoder bias done', round(time.time() - t0, 1), flush=True)
    FB = pd.DataFrame(front_rows); FB.to_csv(C.OUT_RES + 'decoder_bias_front.csv', index=False)
    pd.DataFrame(summ).to_csv(C.OUT_RES + 'decoder_bias_summary.csv', index=False)

    # ---------------------------------------------------------------- (b) hard points
    attrs = []; rates = []
    for k in insts:
        I = C.get_inst(k); fd = I.fd
        Fl = np.round(fd.df['loss_kw'].to_numpy(), 6); Fl[~fd.feas] = np.inf
        minloss = np.where(Fl == Fl.min())[0]
        fset = set(I.front_cfgs.tolist())
        for vid in range(len(I.PF)):
            cf = [c for c in I.front_cfgs if I.vec_id[c] == vid]
            best = None
            for c in cf:
                nb = fd.neighbour_cfgs(c); nb = list(dict.fromkeys(nb))
                Fn = I.F[nb]; f = I.F[c]; feasn = fd.feas[nb]
                dom = int(np.sum(feasn & np.all(Fn <= f, 1) & np.any(Fn < f, 1)))
                rec = dict(instance=k, vec_id=vid, n_configs_with_vector=len(cf), cfg_id=c,
                           open_1based=str((fd.opens[c] + 1).tolist()),
                           **{f'obj{j+1}_{o}': I.PF[vid, j] for j, o in enumerate(I.objs)},
                           exch_dist_to_minloss=min(exchange_distance(fd, c, m) for m in minloss),
                           n_neighbours=len(nb), n_nb_feasible=int(feasn.sum()), n_nb_dominating=dom,
                           n_nb_better_loss=int(np.sum(feasn & (Fn[:, 0] < f[0]))),
                           n_nb_better_obj2=int(np.sum(feasn & (Fn[:, 1] < f[1]))),
                           n_nb_dominated_by_point=int(np.sum(feasn & np.all(f <= Fn, 1) & np.any(f < Fn, 1))),
                           n_nb_on_front=int(sum(1 for x in nb if x in fset)),
                           min_exch_dist_other_front_vector=min([exchange_distance(fd, c, x) for x in I.front_cfgs
                                                                 if I.vec_id[x] != vid] or [0]))
                if best is None or rec['exch_dist_to_minloss'] < best['exch_dist_to_minloss']: best = rec
            fbr = FB[(FB.feeder == I.spec['feeder']) & FB.cfg_id.isin(cf)]
            best['p_E2_vector'] = float(fbr.p_E2_exact.sum()); best['ratio_E2_vector'] = float(fbr.p_E2_exact.sum() * fd.N)
            best['p_E1R_vector'] = float(fbr.p_E1R_exact.sum()); best['ratio_E1R_vector'] = float(fbr.p_E1R_exact.sum() * fd.N)
            attrs.append(best)
        raw = C.OUT_RES + f'raw_{k}.csv'
        if os.path.exists(raw):
            R = pd.read_csv(raw, dtype={'found_bits': str})
            for (alg, enc, B), g in R.groupby(['alg', 'enc', 'budget']):
                bits = np.array([[ch == '1' for ch in s.zfill(len(I.PF))] for s in g.found_bits])
                for vid in range(len(I.PF)):
                    rates.append(dict(instance=k, variant=f'{alg}-{enc}', alg=alg, enc=enc, budget=B, vec_id=vid,
                                      frac_runs_found=float(bits[:, vid].mean()), n_runs=len(g)))
    A = pd.DataFrame(attrs)
    # front connectivity under branch exchange (vector level, via any configuration)
    comp = []
    for k in insts:
        I = C.get_inst(k); fd = I.fd; fc = list(I.front_cfgs); idx = {c: i for i, c in enumerate(fc)}
        par = list(range(len(fc)))
        def f_(a):
            while par[a] != a: par[a] = par[par[a]]; a = par[a]
            return a
        for c in fc:
            for x in fd.neighbour_cfgs(c):
                if x in idx: par[f_(idx[c])] = f_(idx[x])
        roots = {c: f_(idx[c]) for c in fc}
        vroot = {}
        for c in fc: vroot.setdefault(int(I.vec_id[c]), roots[c])
        sizes = pd.Series(list(vroot.values())).value_counts()
        for v, r in vroot.items():
            comp.append(dict(instance=k, vec_id=v, front_component=int(r), front_component_size_vectors=int(sizes[r]),
                             n_front_components=int(len(sizes))))
    A = A.merge(pd.DataFrame(comp), on=['instance', 'vec_id'])
    A.to_csv(C.OUT_RES + 'hard_point_attrs.csv', index=False)
    if rates:
        RT = pd.DataFrame(rates); RT.to_csv(C.OUT_RES + 'hard_points_find_rates.csv', index=False)
        # relation of per-point find rates (large budget) to point attributes (Spearman over front vectors)
        cor = []
        big = RT.groupby('instance').budget.transform('max'); RL = RT[RT.budget == big].copy()
        RL['group'] = np.where(RL.alg == 'PLS', 'PLS', np.where(RL.alg == 'RS', 'RS-' + RL.enc, 'MOEAs-' + RL.enc))
        G = RL.groupby(['instance', 'group', 'vec_id']).frac_runs_found.mean().reset_index()
        for (ik, grp), g in G.groupby(['instance', 'group']):
            a = A[A.instance == ik].set_index('vec_id').loc[g.vec_id]
            for att in ['exch_dist_to_minloss', 'n_nb_dominated_by_point', 'n_nb_on_front', 'min_exch_dist_other_front_vector',
                        'ratio_E2_vector', 'ratio_E1R_vector', 'front_component_size_vectors']:
                x = a[att].to_numpy(float); y = g.frac_runs_found.to_numpy(float)
                rho, p = (stats.spearmanr(x, y) if np.std(x) > 0 and np.std(y) > 0 else (np.nan, np.nan))
                cor.append(dict(instance=ik, group=grp, attribute=att, n_vectors=len(g), spearman_rho=rho, p_value=p,
                                mean_find_rate=float(y.mean()), min_find_rate=float(y.min()),
                                hardest_vec_id=int(g.vec_id.iloc[int(np.argmin(y))])))
        pd.DataFrame(cor).to_csv(C.OUT_RES + 'hard_points_correlates.csv', index=False)

    # ---------------------------------------------------------------- (c) run-1 plateau 0.982033
    I = C.get_inst('69-R0'); r1 = pd.read_csv(os.path.join(C.IN_RES, 'raw_metrics.csv'))
    r1 = r1[(r1.feeder == 69)]
    plat = r1[np.round(r1.hv_ratio, 6) == 0.982033]
    cnt = plat.groupby(['budget', 'alg', 'enc']).size().reset_index(name='n_runs_at_0.982033')
    res = []
    for j in range(len(I.PF)):
        keep = np.ones(len(I.PF), bool); keep[j] = False
        res.append(dict(missing_vec_id=j, hv_ratio_without=C.hv(I.PFn[keep]) / I.hv_exact))
    R = pd.DataFrame(res); R['matches_0.982033'] = np.round(R.hv_ratio_without, 6) == 0.982033
    R = R.merge(A[A.instance == '69-R0'][['vec_id', 'cfg_id', 'open_1based', 'obj1_loss_kw', 'obj2_ENS_R0', 'exch_dist_to_minloss',
                                         'n_neighbours', 'n_nb_on_front', 'n_nb_better_loss', 'n_nb_better_obj2', 'n_nb_dominated_by_point',
                                         'min_exch_dist_other_front_vector',
                                         'front_component_size_vectors', 'p_E2_vector', 'ratio_E2_vector', 'p_E1R_vector',
                                         'ratio_E1R_vector']], left_on='missing_vec_id', right_on='vec_id', how='left')
    R.to_csv(C.OUT_RES + 'plateau_0982033.csv', index=False)
    m = R[R['matches_0.982033']]
    info = dict(run1_runs_at_plateau_69bus_by_budget=plat.groupby('budget').size().to_dict(),
                run1_runs_at_plateau_by_variant=cnt.to_dict(orient='records'),
                matching_single_missing_vectors=m[['missing_vec_id', 'cfg_id', 'open_1based', 'obj1_loss_kw', 'obj2_ENS_R0']].to_dict(orient='records'),
                run1_plateau_runs_n_found=plat.n_found.value_counts().to_dict(),
                run1_plateau_missing_sets_matching_hv=plateau_subsets(I, sorted(set(int(x) for x in plat.n_found))),
                run1_plateau_runs_frac_of_69bus_moea_runs=float(len(plat) / max(1, len(r1))),
                run2_plateau=run2_plateau(I),
                run1_plateau_reruns=rerun_run1_plateau(I, plat),
                note='hv_ratio_without = HV ratio of the exact front with that single vector removed; the plateau value equals it for the listed vector(s)')
    # E1 genotype distances: for each 69-R0 front vector, nearest (Hamming, then L1 index distance) genotype
    # among the vectors found by the plateau runs (missing set from the deterministic run-1 re-runs)
    miss = info['run1_plateau_reruns'][0]['missing_vec_ids'] if info['run1_plateau_reruns'] else []
    fd = I.fd; Gt = {}
    for v in range(len(I.PF)):
        idx = np.where(np.isin(fd.e1_cfg, [c for c in I.front_cfgs if I.vec_id[c] == v]))[0]
        Gt[v] = np.stack(np.unravel_index(idx, tuple(int(x) for x in fd.sizes)), 1)
    gd = []
    for v in range(len(I.PF)):
        fnd = [u for u in range(len(I.PF)) if u not in miss and u != v]
        best = None
        for u in fnd:
            H = (Gt[v][:, None, :] != Gt[u][None, :, :]).sum(2); L1 = np.abs(Gt[v][:, None, :] - Gt[u][None, :, :]).sum(2)
            i, j = np.unravel_index(np.lexsort((L1.ravel(), H.ravel()))[0], H.shape)
            cand = (int(H[i, j]), int(L1[i, j]), u)
            if best is None or cand[:2] < best[:2]: best = cand
        gd.append(dict(vec_id=v, missed_by_plateau_runs=v in miss, open_1based=str((fd.opens[[c for c in I.front_cfgs if I.vec_id[c] == v][0]] + 1).tolist()),
                       e1_genotype=str(Gt[v][0].tolist()), n_e1_genotypes=len(Gt[v]), nearest_found_vec=best[2],
                       min_hamming_to_found=best[0], l1_index_distance_to_found=best[1]))
    pd.DataFrame(gd).to_csv(C.OUT_RES + 'plateau_genotype_distances.csv', index=False)
    json.dump(info, open(C.OUT_RES + 'plateau_0982033.json', 'w'), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str)[:3000]); print('total', round(time.time() - t0, 1))
