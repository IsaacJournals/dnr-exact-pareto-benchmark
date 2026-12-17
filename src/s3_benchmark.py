"""Step 4: MOEA benchmark on F2E = (Ploss, ENS_R0), unconstrained (infeasible = no power-flow
solution), using the precomputed exhaustive tables as the evaluation function.

Each run is executed once at the larger budget; because none of the algorithms adapts to the
budget, the state after the first B_small evaluations is identical to a run stopped at B_small.
All metrics are computed on the best-so-far archive of the first B evaluations (exact
truncation of the evaluation log), at B_small and B_large and at checkpoints every 100 evals.

Usage: python s3_benchmark.py [nproc] [--quick]
"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from pareto import round_obj
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
OBJ = ['loss_kw', 'ENS_R0']
BUDGETS = {'33': (2000, 10000), '69': (5000, 25000)}
POP = 50
SEEDS = list(range(30))
CKPT = 100
ALGS = ['NSGA2', 'NSGA3', 'SPEA2', 'MOEAD', 'SMSEMOA', 'AGEMOEA', 'RS']
ENCS = ['E1R', 'E1P', 'E2']   # loop-integer+repair, loop-integer+penalty, random-key Kruskal

# ------------------------------------------------------------------ per-feeder lookup data
class Inst:
    def __init__(self, name):
        self.name = name
        d = core.load_feeder(name); self.d = d
        df = pd.read_parquet(os.path.join(RES, f'configs_{name}.parquet'))
        m = core.cyclomatic(d); self.m = m; self.L = d['L']
        opens = df[[f'open{j+1}' for j in range(m)]].to_numpy().astype(np.int64) - 1
        self.opens = opens
        feas = df['conv'].to_numpy()
        F = np.column_stack([round_obj(c, df[c].to_numpy()) for c in OBJ])
        F[~feas] = np.nan; self.F = F; self.feas = feas
        fr = pd.read_csv(os.path.join(RES, f'front_{name}_F2E_U.csv'))
        PF = np.unique(fr[[c + '_r' for c in OBJ]].to_numpy(), axis=0)
        self.PF = PF; self.ideal = PF.min(0); self.nadir = PF.max(0)
        self.vec_id = np.full(len(df), -1, np.int32)
        for i, row in fr.iterrows():
            self.vec_id[int(row['cfg_id'])] = int(np.where(np.all(PF == row[[c + '_r' for c in OBJ]].to_numpy(float), 1))[0][0])
        self.Fmax = np.nanmax(F, 0)                       # worst feasible value (penalty scale)
        self.PFn = self.norm(PF); self.hv_exact = hv2d(self.PFn)
        # bitmask -> cfg id
        w = (np.int64(1) << np.arange(self.L, dtype=object)) if self.L > 62 else None
        self.key2cfg = {}
        for i, o in enumerate(opens.tolist()):
            self.key2cfg[sum(1 << k for k in o)] = i
        # E1 loop encoding: mixed-radix table gene-vector -> cfg (-1 non-radial) and violation v
        self.loops = [np.array(lp) for lp in d['lp']]
        self.sizes = np.array([len(lp) for lp in self.loops])
        self.radix = np.concatenate([np.cumprod(self.sizes[::-1])[::-1][1:], [1]]).astype(np.int64)
        B = core.fundamental_cycle_matrix(d)
        grids = np.stack(np.meshgrid(*[np.arange(s) for s in self.sizes], indexing='ij'), -1).reshape(-1, m)
        Ochoice = np.stack([self.loops[j][grids[:, j]] for j in range(m)], 1)
        self.e1_cfg = np.full(len(grids), -1, np.int32)
        self.e1_v = np.zeros(len(grids), np.int8)
        for s in range(0, len(grids), 400000):
            Oc = Ochoice[s:s + 400000]
            self.e1_v[s:s + 400000] = m - gf2_rank(B[:, Oc].transpose(1, 0, 2))
        ok = self.e1_v == 0
        keys = (np.sort(Ochoice[ok], 1))
        self.e1_cfg[np.where(ok)[0]] = [self.key2cfg[sum(1 << int(k) for k in row)] for row in keys]
        self.frac_e1_radial = float(ok.mean())
        # adjacency for Kruskal / local search
        self.fb = d['fb']; self.tb = d['tb']; self.nodes = d['nodes']; self.S0 = d['S0']

    def norm(self, F):
        return (F - self.ideal) / (self.nadir - self.ideal)

    def e1_index(self, X):
        return (np.asarray(X, np.int64) * self.radix).sum(1)

    def kruskal(self, keys):
        """random-key decoding: minimum spanning tree w.r.t. branch keys -> open set."""
        parent = {v: v for v in self.nodes}
        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        opens = []
        for k in np.argsort(keys, kind='stable'):
            a, b = f(self.fb[k]), f(self.tb[k])
            if a == b: opens.append(int(k))
            else: parent[a] = b
        return opens

def gf2_rank(M):
    M = M.copy(); N, r, c_ = M.shape; rank = np.zeros(N, np.int64); ar = np.arange(N)
    row = np.zeros(N, np.int64)
    for c in range(c_):
        # pivot among rows >= current row index (per sample)
        idx = np.arange(r)[None, :] >= row[:, None]
        cand = (M[:, :, c] == 1) & idx
        has = cand.any(1)
        piv = cand.argmax(1)
        h = np.where(has)[0]
        if len(h) == 0: continue
        rr = row[h]; pp = piv[h]
        a = M[h, rr].copy(); b = M[h, pp].copy(); M[h, rr] = b; M[h, pp] = a
        prow = M[h, rr]                                   # (h, c_)
        col = M[h, :, c].copy(); col[np.arange(len(h)), rr] = 0
        M[h] ^= (col[:, :, None] & prow[:, None, :])
        row[h] += 1
    return row

def hv2d(P, ref=1.1):
    P = P[np.all(P < ref, 1)]
    if len(P) == 0: return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv = 0.0; best = ref
    for x, y in P:
        if y < best:
            hv += (ref - x) * (best - y); best = y
    return hv

# ------------------------------------------------------------------ evaluation logger
class Logger:
    def __init__(self, inst, budget):
        self.inst = inst; self.log = []; self.budget = budget; self.n_repair_checks = 0
    def eval_cfg(self, cfgs):
        """cfgs: list/array of cfg ids (-1 non-radial). Returns objective matrix with penalties."""
        I = self.inst; out = np.empty((len(cfgs), 2))
        for i, c in enumerate(cfgs):
            self.log.append(int(c) if (c >= 0 and I.feas[c]) else -1)
            if c >= 0 and I.feas[c]: out[i] = I.F[c]
            else: out[i] = I.Fmax * 1.5
        return out

# ------------------------------------------------------------------ pymoo problem / repair
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling, FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize

class DNRProblem(Problem):
    def __init__(self, inst, enc, logger):
        self.inst, self.enc, self.lg = inst, enc, logger
        if enc == 'E2':
            super().__init__(n_var=inst.L, n_obj=2, xl=0.0, xu=1.0)
        else:
            super().__init__(n_var=inst.m, n_obj=2, xl=np.zeros(inst.m), xu=inst.sizes - 1.0, vtype=int)
    def _evaluate(self, X, out, *a, **k):
        I = self.inst
        if self.enc == 'E2':
            cfgs = [I.key2cfg[sum(1 << o for o in I.kruskal(x))] for x in X]
            out['F'] = self.lg.eval_cfg(cfgs)
        else:
            Xi = np.clip(np.rint(X).astype(np.int64), 0, I.sizes - 1)
            idx = I.e1_index(Xi); cfgs = I.e1_cfg[idx]
            F = self.lg.eval_cfg(cfgs)
            if self.enc == 'E1P':  # graded penalty: (1.5 + v) * worst feasible value
                v = I.e1_v[idx].astype(float)
                F = np.where((cfgs >= 0)[:, None], F, I.Fmax[None, :] * (1.5 + v[:, None]))
            out['F'] = F

class LoopRepair(Repair):
    """Resample single random genes until the decoded open set is radial (max 50 tries),
    then fall back to resampling the whole vector. Radiality checks are not objective
    evaluations; their number is logged."""
    def __init__(self, inst, logger, seed):
        super().__init__(); self.inst = inst; self.lg = logger; self.rng = np.random.default_rng(10_000 + seed)
    def _do(self, problem, X, **kw):
        I = self.inst; X = np.clip(np.rint(X), 0, I.sizes - 1).astype(np.int64)
        for i in range(len(X)):
            x = X[i]; t = 0
            while I.e1_cfg[I.e1_index(x[None])[0]] < 0:
                self.lg.n_repair_checks += 1; t += 1
                if t <= 50:
                    j = self.rng.integers(I.m); x[j] = self.rng.integers(I.sizes[j])
                else:
                    x[:] = self.rng.integers(0, I.sizes)
            X[i] = x
        return X.astype(float)

def make_alg(alg, enc, inst, logger, seed):
    if enc == 'E2':
        samp = FloatRandomSampling(); cx = SBX(prob=0.9, eta=15); mut = PM(eta=20)
    else:
        samp = IntegerRandomSampling()
        cx = SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair())
        mut = PM(eta=20, vtype=float, repair=RoundingRepair())
    kw = dict(sampling=samp, crossover=cx, mutation=mut)
    if enc == 'E1R': kw['repair'] = LoopRepair(inst, logger, seed)
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.algorithms.moo.spea2 import SPEA2
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.algorithms.moo.age import AGEMOEA
    rd = get_reference_directions('das-dennis', 2, n_partitions=POP - 1)
    if alg == 'NSGA2': return NSGA2(pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'NSGA3': return NSGA3(ref_dirs=rd, pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'SPEA2': return SPEA2(pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'MOEAD': return MOEAD(ref_dirs=rd, n_neighbors=20, prob_neighbor_mating=0.9, **kw)
    if alg == 'SMSEMOA': return SMSEMOA(pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'AGEMOEA': return AGEMOEA(pop_size=POP, eliminate_duplicates=True, **kw)
    raise ValueError(alg)

# ------------------------------------------------------------------ baselines
def random_search(inst, enc, lg, seed, budget):
    rng = np.random.default_rng(seed); prob = DNRProblem(inst, enc, lg)
    rep = LoopRepair(inst, lg, seed) if enc == 'E1R' else None
    while len(lg.log) < budget:
        if enc == 'E2': X = rng.random((POP, inst.L))
        else:
            X = rng.integers(0, inst.sizes, size=(POP, inst.m)).astype(float)
            if rep is not None: X = rep._do(None, X)
        out = {}; prob._evaluate(X, out)

def neighbours(inst, opens):
    """branch-exchange neighbourhood of a radial configuration (always radial)."""
    I = inst; oset = set(opens); adj = {v: [] for v in I.nodes}
    for k in range(I.L):
        if k not in oset:
            adj[I.fb[k]].append((I.tb[k], k)); adj[I.tb[k]].append((I.fb[k], k))
    par = {I.S0: (None, None)}; order = [I.S0]; depth = {I.S0: 0}
    for u in order:
        for v, k in adj[u]:
            if v not in par: par[v] = (u, k); depth[v] = depth[u] + 1; order.append(v)
    res = []
    for e in opens:
        a, b = I.fb[e], I.tb[e]; cyc = []
        while a != b:
            if depth[a] >= depth[b]: cyc.append(par[a][1]); a = par[a][0]
            else: cyc.append(par[b][1]); b = par[b][0]
        for f in cyc:
            res.append(sorted((oset - {e}) | {f}))
    return res

def pareto_local_search(inst, lg, seed, budget):
    """Pareto local search (Paquete et al. 2004) with branch-exchange moves; random-key
    random restarts when the archive is fully explored. Already-evaluated configurations
    are memoised (not re-evaluated)."""
    from pareto import nondominated_mask_small
    rng = np.random.default_rng(seed); seen = {}; arch = {}  # cfg -> explored flag
    def ev(cfg):
        if cfg in seen: return seen[cfg]
        f = lg.eval_cfg([cfg])[0]; seen[cfg] = inst.feas[cfg]; return seen[cfg]
    def add(cfg):
        if not inst.feas[cfg]: return
        cand = list(arch.keys()) + [cfg]
        F = inst.F[cand]; nd = nondominated_mask_small(F)
        if not nd[-1]: return
        new = {c: arch.get(c, False) for c, keep in zip(cand, nd) if keep}
        arch.clear(); arch.update(new)
    while len(lg.log) < budget:
        unexpl = [c for c, ex in arch.items() if not ex]
        if not unexpl:
            c0 = inst.key2cfg[sum(1 << o for o in inst.kruskal(rng.random(inst.L)))]
            if c0 not in seen:
                ev(c0); add(c0)
            elif inst.feas[c0] and c0 not in arch:
                add(c0)
            unexpl = [c for c, ex in arch.items() if not ex]
            if not unexpl: continue
        c = unexpl[rng.integers(len(unexpl))]
        nb = neighbours(inst, inst.opens[c].tolist()); rng.shuffle(nb)
        for o in nb:
            if len(lg.log) >= budget: break
            cn = inst.key2cfg[sum(1 << k for k in o)]
            if cn in seen: continue
            ev(cn); add(cn)
        if c in arch: arch[c] = True

# ------------------------------------------------------------------ metrics
def metrics_from_log(inst, log, budgets):
    """Exact best-so-far archive metrics. Returns dict per budget + anytime curve + evals-to-X."""
    from pareto import nondominated_mask_small
    log = np.asarray(log); Bmax = max(budgets)
    arch = np.empty((0, 2)); arch_ids = []
    found = np.zeros(len(inst.PF), bool)
    hvr = 0.0; curve = []; e99 = np.nan; e100 = np.nan
    res = {}
    for t in range(Bmax):
        c = log[t] if t < len(log) else -1
        if c >= 0:
            if inst.vec_id[c] >= 0: found[inst.vec_id[c]] = True
            f = inst.F[c]
            if not (len(arch) and np.any(np.all(arch <= f, 1))):
                keep = ~np.all(f <= arch, 1)
                arch = np.vstack([arch[keep], f]); arch_ids = [a for a, k in zip(arch_ids, keep) if k] + [c]
                hvr = hv2d(inst.norm(arch)) / inst.hv_exact
                if np.isnan(e99) and hvr >= 0.99 - 1e-12: e99 = t + 1
                if np.isnan(e100) and found.all(): e100 = t + 1
        n = t + 1
        if n % CKPT == 0: curve.append((n, hvr, found.mean()))
        if n in budgets:
            A = inst.norm(arch); Z = inst.PFn
            d = np.maximum(A[None, :, :] - Z[:, None, :], 0.0)
            igdp = np.sqrt((d ** 2).sum(2)).min(1).mean()
            gd = np.sqrt(((A[:, None, :] - Z[None, :, :]) ** 2).sum(2)).min(1).mean()
            res[n] = dict(hv_ratio=hvr, igd_plus=igdp, gd=gd, frac_found=found.mean(), n_found=int(found.sum()),
                          archive_size=len(arch), n_infeasible_evals=int((log[:n] < 0).sum()),
                          n_unique_cfgs=int(len(np.unique(log[:n][log[:n] >= 0]))),
                          evals_to_99hv=e99 if not np.isnan(e99) else np.nan,
                          evals_to_full_front=e100 if not np.isnan(e100) else np.nan)
    return res, curve

# ------------------------------------------------------------------ one run
_INST = {}
def get_inst(name):
    if name not in _INST: _INST[name] = Inst(name)
    return _INST[name]

def one_run(args):
    name, alg, enc, seed = args
    inst = get_inst(name); bs = BUDGETS[name]; Bmax = max(bs)
    lg = Logger(inst, Bmax); t0 = time.process_time(); w0 = time.time()
    if alg == 'RS': random_search(inst, enc, lg, seed, Bmax)
    elif alg == 'PLS': pareto_local_search(inst, lg, seed, Bmax)
    else:
        a = make_alg(alg, enc, inst, lg, seed)
        minimize(DNRProblem(inst, enc, lg), a, ('n_eval', Bmax), seed=seed, verbose=False, copy_algorithm=False)
    cpu = time.process_time() - t0; wall = time.time() - w0
    assert len(lg.log) >= Bmax, (name, alg, enc, seed, len(lg.log))
    res, curve = metrics_from_log(inst, lg.log[:Bmax], bs)
    rows = []
    for B, r in res.items():
        rows.append(dict(feeder=name, alg=alg, enc=enc, seed=seed, budget=B, budget_level='small' if B == bs[0] else 'large',
                         **r, repair_checks=lg.n_repair_checks, cpu_s_full_run=cpu, wall_s_full_run=wall, n_evals_total=len(lg.log)))
    cur = [dict(feeder=name, alg=alg, enc=enc, seed=seed, evals=n, hv_ratio=h, frac_found=ff) for n, h, ff in curve]
    return rows, cur

def tasks(quick=False):
    T = []
    seeds = SEEDS[:2] if quick else SEEDS
    for name in ['33', '69']:
        for seed in seeds:
            for alg in ALGS:
                for enc in ENCS:
                    T.append((name, alg, enc, seed))
            T.append((name, 'PLS', 'tree', seed))
    return T

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    quick = '--quick' in sys.argv
    T = tasks(quick)
    # longest first (69-bus) for load balance
    T.sort(key=lambda t: (t[0] != '69', t[1] != 'MOEAD'))
    for nm in ['33', '69']:
        I = get_inst(nm)
        print(nm, 'PF size', len(I.PF), 'E1 genotype space', len(I.e1_cfg), 'radial frac', I.frac_e1_radial, flush=True)
    suffix = '_quick' if quick else ''
    rows, curves = [], []; t0 = time.time()
    with Pool(nproc) as p:
        for i, (r, c) in enumerate(p.imap_unordered(one_run, T, chunksize=1)):
            rows += r; curves += c
            if i % 20 == 0 or i == len(T) - 1:
                print(f'{i+1}/{len(T)} done, {time.time()-t0:.0f}s, last {r[0]["feeder"]} {r[0]["alg"]} {r[0]["enc"]} '
                      f'seed {r[0]["seed"]} hv {r[-1]["hv_ratio"]:.4f} wall {r[0]["wall_s_full_run"]:.1f}s', flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(RES, f'raw_metrics{suffix}.csv'), index=False)
    pd.DataFrame(rows).sort_values(['feeder', 'budget', 'alg', 'enc', 'seed']).to_csv(os.path.join(RES, f'raw_metrics{suffix}.csv'), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(RES, f'anytime_curves{suffix}.csv.gz'), index=False)
    print('total', time.time() - t0)
