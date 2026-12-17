"""Run-2 shared code: instances, unique-evaluation accounting (per-run cache for every
algorithm), encodings/operators, algorithm factory with the tuning grid, PLS, random search,
and metrics on the archive AND on the final population.

Changes w.r.t. run 1 (src/s3_benchmark.py, kept untouched):
 * every algorithm evaluates through `Evaluator`, a per-run cache: the budget is the number of
   UNIQUE evaluations (first look-up of a key); repeated keys cost 0. Keys: configuration id for
   radial decodes (feasible or without power-flow solution), and the loop-genotype index for
   non-radial E1P decodes (each distinct infeasible genotype costs one evaluation).
 * termination by unique-evaluation count (plus a raw-evaluation safety cap, logged).
 * k objectives (2 or 3), 6+1 instances, tuning grid, final-population metrics.
"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.dirname(HERE); ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
import core  # noqa: E402
from pareto import round_obj, nondominated_mask_small  # noqa: E402
warnings.filterwarnings('ignore')

IN_RES = os.path.join(ROOT, 'results')                       # run-1 inputs (local copy)
OUT = os.environ.get('PARETO_OUT', ROOT)                     # outputs: repo root by default
OUT_RES = os.path.join(OUT, 'results', 'run2') + '/'
OUT_FIG = os.path.join(OUT, 'figures', 'run2') + '/'
OUT_LOG = os.path.join(OUT, 'logs', 'run2') + '/'
CACHE = os.path.join(ROOT, 'cache_run2')
for _d in (OUT_RES, OUT_FIG, OUT_LOG, CACHE):
    os.makedirs(_d, exist_ok=True)

INSTANCES = {
    '33-R0': dict(feeder='33', objs=['loss_kw', 'ENS_R0'], front='front_33_F2E_U.csv', primary=True),
    '33-R1': dict(feeder='33', objs=['loss_kw', 'ENS_R1'], front='front_33_F2E_R1_U.csv', primary=False),
    '33-R2': dict(feeder='33', objs=['loss_kw', 'ENS_R2'], front='front_33_F2E_R2_U.csv', primary=False),
    '69-R0': dict(feeder='69', objs=['loss_kw', 'ENS_R0'], front='front_69_F2E_U.csv', primary=True),
    '69-R1': dict(feeder='69', objs=['loss_kw', 'ENS_R1'], front='front_69_F2E_R1_U.csv', primary=False),
    '69-R2': dict(feeder='69', objs=['loss_kw', 'ENS_R2'], front='front_69_F2E_R2_U.csv', primary=False),
    '69-R0-F3': dict(feeder='69', objs=['loss_kw', 'ENS_R0', 'SAIDI_R0'], front='front_69_F3_U.csv', primary=False),
}
BI6 = ['33-R0', '33-R1', '33-R2', '69-R0', '69-R1', '69-R2']
BUDGETS = {'33': (2000, 10000), '69': (5000, 25000)}
RAW_CAP_FACTOR = 5           # stagnation cap: raw (incl. repeated) look-ups <= 5 x large budget (see PROTOCOL amendment)
POP = 50
SEEDS = list(range(30))
TUNE_SEEDS = [100, 101, 102, 103, 104]
CKPT = 100
MOEAS = ['NSGA2', 'NSGA3', 'SPEA2', 'MOEAD', 'SMSEMOA', 'AGEMOEA']
ENCS = ['E1R', 'E1P', 'E2']

# ------------------------------------------------------------------ tuning grid (same for every MOEA)
# S1 = run-1 configuration; S2 = objectives divided by the base-case (all ties open) objective
# values (a-priori knowledge; positive scaling leaves Pareto dominance unchanged but changes
# scale-dependent components: Tchebycheff/PBI decomposition, SPEA2 density, crowding);
# S3 = S2 with more explorative variation (SBX eta 5, PM eta 5).
# MOEA/D additionally gets neighbourhood size T = 10 with S2 and S3 (the two extra settings).
GRID = {
    'S1': dict(scale=False, eta_c=15, eta_m=20, T=20),
    'S2': dict(scale=True, eta_c=15, eta_m=20, T=20),
    'S3': dict(scale=True, eta_c=5, eta_m=5, T=20),
    'S2T10': dict(scale=True, eta_c=15, eta_m=20, T=10),
    'S3T10': dict(scale=True, eta_c=5, eta_m=5, T=10),
}
def grid_for(alg):
    return ['S1', 'S2', 'S3', 'S2T10', 'S3T10'] if alg == 'MOEAD' else ['S1', 'S2', 'S3']

# ------------------------------------------------------------------ helpers
def gf2_rank(M):
    M = M.copy(); N, r, c_ = M.shape
    row = np.zeros(N, np.int64)
    for c in range(c_):
        idx = np.arange(r)[None, :] >= row[:, None]
        cand = (M[:, :, c] == 1) & idx
        has = cand.any(1); piv = cand.argmax(1); h = np.where(has)[0]
        if len(h) == 0: continue
        rr = row[h]; pp = piv[h]
        a = M[h, rr].copy(); b = M[h, pp].copy(); M[h, rr] = b; M[h, pp] = a
        prow = M[h, rr]
        col = M[h, :, c].copy(); col[np.arange(len(h)), rr] = 0
        M[h] ^= (col[:, :, None] & prow[:, None, :])
        row[h] += 1
    return row

def hv2d(P, ref=1.1):
    P = np.asarray(P, float)
    P = P[np.all(P < ref, 1)]
    if len(P) == 0: return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv = 0.0; best = ref
    for x, y in P:
        if y < best:
            hv += (ref - x) * (best - y); best = y
    return hv

def hv(P, ref=1.1):
    """Exact hypervolume (minimisation) for 2 or 3 objectives, reference point ref in every
    normalised objective. 3-D: sweep over the third objective with exact 2-D slices."""
    P = np.asarray(P, float)
    if P.ndim != 2 or len(P) == 0: return 0.0
    if P.shape[1] == 2: return hv2d(P, ref)
    P = P[np.all(P < ref, 1)]
    if len(P) == 0: return 0.0
    P = P[np.argsort(P[:, 2], kind='stable')]
    zs = np.append(P[:, 2], ref); tot = 0.0
    for i in range(len(P)):
        dz = zs[i + 1] - zs[i]
        if dz > 0: tot += dz * hv2d(P[:i + 1, :2], ref)
    return tot

# ------------------------------------------------------------------ feeder (encoding tables)
class Feeder:
    def __init__(self, name):
        self.name = name
        d = core.load_feeder(name); self.d = d
        df = pd.read_parquet(os.path.join(IN_RES, f'configs_{name}.parquet')); self.df = df
        m = core.cyclomatic(d); self.m = m; self.L = d['L']
        self.opens = df[[f'open{j+1}' for j in range(m)]].to_numpy().astype(np.int64) - 1
        self.feas = df['conv'].to_numpy().astype(bool)
        self.N = len(df)
        self.key2cfg = {}
        for i, o in enumerate(self.opens.tolist()):
            self.key2cfg[sum(1 << k for k in o)] = i
        self.loops = [np.array(lp) for lp in d['lp']]
        self.sizes = np.array([len(lp) for lp in self.loops])
        self.radix = np.concatenate([np.cumprod(self.sizes[::-1])[::-1][1:], [1]]).astype(np.int64)
        cf = os.path.join(CACHE, f'e1_{name}.npz')
        if os.path.exists(cf):
            z = np.load(cf); self.e1_cfg = z['cfg']; self.e1_v = z['v']
        else:
            B = core.fundamental_cycle_matrix(d)
            grids = np.stack(np.meshgrid(*[np.arange(s) for s in self.sizes], indexing='ij'), -1).reshape(-1, m)
            Och = np.stack([self.loops[j][grids[:, j]] for j in range(m)], 1)
            self.e1_cfg = np.full(len(grids), -1, np.int32); self.e1_v = np.zeros(len(grids), np.int8)
            for s in range(0, len(grids), 400000):
                Oc = Och[s:s + 400000]
                self.e1_v[s:s + 400000] = m - gf2_rank(B[:, Oc].transpose(1, 0, 2))
            ok = self.e1_v == 0
            keys = np.sort(Och[ok], 1)
            self.e1_cfg[np.where(ok)[0]] = [self.key2cfg[sum(1 << int(k) for k in row)] for row in keys]
            np.savez(cf, cfg=self.e1_cfg, v=self.e1_v)
        self.frac_e1_radial = float((self.e1_v == 0).mean())
        self.fb = d['fb']; self.tb = d['tb']; self.nodes = d['nodes']; self.S0 = d['S0']
        base = sum(1 << k for k in range(self.L - m, self.L))   # all tie switches open
        self.base_cfg = self.key2cfg[base]

    def e1_index(self, X):
        return (np.asarray(X, np.int64) * self.radix).sum(1)

    def kruskal(self, keys):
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

    def kruskal_cfg(self, keys):
        return self.key2cfg[sum(1 << o for o in self.kruskal(keys))]

    def neighbours(self, opens):
        """branch-exchange neighbourhood (always radial), list of sorted open lists."""
        oset = set(opens); adj = {v: [] for v in self.nodes}
        for k in range(self.L):
            if k not in oset:
                adj[self.fb[k]].append((self.tb[k], k)); adj[self.tb[k]].append((self.fb[k], k))
        par = {self.S0: (None, None)}; order = [self.S0]; depth = {self.S0: 0}
        for u in order:
            for v, k in adj[u]:
                if v not in par: par[v] = (u, k); depth[v] = depth[u] + 1; order.append(v)
        res = []
        for e in opens:
            a, b = self.fb[e], self.tb[e]; cyc = []
            while a != b:
                if depth[a] >= depth[b]: cyc.append(par[a][1]); a = par[a][0]
                else: cyc.append(par[b][1]); b = par[b][0]
            for f_ in cyc:
                res.append(sorted((oset - {e}) | {f_}))
        return res

    def neighbour_cfgs(self, cfg):
        return [self.key2cfg[sum(1 << k for k in o)] for o in self.neighbours(self.opens[cfg].tolist())]

_FEED = {}
def get_feeder(name):
    if name not in _FEED: _FEED[name] = Feeder(name)
    return _FEED[name]

# ------------------------------------------------------------------ instance
class Instance:
    def __init__(self, key):
        spec = INSTANCES[key]; self.key = key; self.spec = spec
        fd = get_feeder(spec['feeder']); self.fd = fd
        self.objs = spec['objs']; self.k = len(self.objs)
        F = np.column_stack([round_obj(c, fd.df[c].to_numpy()) for c in self.objs])
        F[~fd.feas] = np.nan; self.F = F
        fr = pd.read_csv(os.path.join(IN_RES, spec['front']))
        cols = [c + '_r' for c in self.objs]
        PF = np.unique(fr[cols].to_numpy(float), axis=0); self.PF = PF
        self.front_cfgs = fr['cfg_id'].to_numpy().astype(int)
        self.ideal = PF.min(0); self.nadir = PF.max(0)
        self.vec_id = np.full(fd.N, -1, np.int32)
        for c in self.front_cfgs:
            self.vec_id[c] = int(np.where(np.all(PF == F[c], 1))[0][0])
        self.Fmax = np.nanmax(F, 0)
        self.Fbase = F[fd.base_cfg].copy()
        self.PFn = self.norm(PF); self.hv_exact = hv(self.PFn)
        self.budgets = BUDGETS[spec['feeder']]

    def norm(self, F):
        return (np.asarray(F, float) - self.ideal) / (self.nadir - self.ideal)

_INST = {}
def get_inst(key):
    if key not in _INST: _INST[key] = Instance(key)
    return _INST[key]

# ------------------------------------------------------------------ evaluator with per-run cache
class Evaluator:
    """Per-run cache. log = unique-evaluation log (cfg id if a feasible configuration was
    evaluated, -1 for an infeasible decode: non-radial (E1P) or no power-flow solution)."""
    def __init__(self, inst, scale):
        self.inst = inst; self.cache = {}; self.log = []; self.raw_at = []
        self.n_raw = 0; self.n_repair_checks = 0
        self.sc = inst.Fbase if scale else np.ones(inst.k)
    def lookup(self, cfg, geno=None, v=0):
        """cfg >= 0 radial configuration; cfg < 0 non-radial genotype (geno = genotype index,
        v = number of independent loops left closed). Returns objective vector (algorithm scale)."""
        I = self.inst; self.n_raw += 1
        key = int(cfg) if cfg >= 0 else -(int(geno) + 1)
        f = self.cache.get(key)
        if f is not None: return f
        if cfg >= 0 and I.fd.feas[cfg]:
            f = I.F[cfg] / self.sc; self.log.append(int(cfg))
        elif cfg >= 0:
            f = I.Fmax * 1.5 / self.sc; self.log.append(-1)
        else:
            f = I.Fmax * (1.5 + v) / self.sc; self.log.append(-1)
        self.raw_at.append(self.n_raw); self.cache[key] = f
        return f
    @property
    def n_unique(self):
        return len(self.log)

# ------------------------------------------------------------------ pymoo glue
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.termination import Termination
from pymoo.core.callback import Callback
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling, FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize

class DNRProblem(Problem):
    def __init__(self, inst, enc, ev):
        self.inst, self.enc, self.ev = inst, enc, ev; fd = inst.fd
        if enc == 'E2':
            super().__init__(n_var=fd.L, n_obj=inst.k, xl=0.0, xu=1.0)
        else:
            super().__init__(n_var=fd.m, n_obj=inst.k, xl=np.zeros(fd.m), xu=fd.sizes - 1.0, vtype=int)
    def decode(self, X):
        fd = self.inst.fd
        if self.enc == 'E2':
            return np.array([fd.kruskal_cfg(x) for x in X]), None, None
        Xi = np.clip(np.rint(X).astype(np.int64), 0, fd.sizes - 1)
        idx = fd.e1_index(Xi)
        return fd.e1_cfg[idx], idx, fd.e1_v[idx]
    def _evaluate(self, X, out, *a, **k):
        cfgs, idx, v = self.decode(X)
        F = np.empty((len(X), self.inst.k))
        for i in range(len(X)):
            if cfgs[i] < 0:
                assert self.enc == 'E1P', 'non-radial decode outside E1P'
                F[i] = self.ev.lookup(-1, idx[i], int(v[i]))
            else:
                F[i] = self.ev.lookup(cfgs[i])
        out['F'] = F; out['cfg'] = cfgs.astype(float)

class LoopRepair(Repair):
    """As in run 1: resample one random gene until radial (max 50 tries), then the whole vector.
    Radiality checks are not objective evaluations (counted in n_repair_checks)."""
    def __init__(self, inst, ev, seed):
        super().__init__(); self.inst = inst; self.ev = ev; self.rng = np.random.default_rng(10_000 + seed)
    def _do(self, problem, X, **kw):
        fd = self.inst.fd; X = np.clip(np.rint(X), 0, fd.sizes - 1).astype(np.int64)
        for i in range(len(X)):
            x = X[i]; t = 0
            while fd.e1_cfg[fd.e1_index(x[None])[0]] < 0:
                self.ev.n_repair_checks += 1; t += 1
                if t <= 50:
                    j = self.rng.integers(fd.m); x[j] = self.rng.integers(fd.sizes[j])
                else:
                    x[:] = self.rng.integers(0, fd.sizes)
            X[i] = x
        return X.astype(float)

class UniqueTermination(Termination):
    def __init__(self, ev, B, raw_cap):
        super().__init__(); self.ev = ev; self.B = B; self.raw_cap = raw_cap
    def _update(self, algorithm):
        if self.ev.n_raw >= self.raw_cap: return 1.0
        return min(1.0, self.ev.n_unique / self.B)

class PopSnap(Callback):
    """Keeps, for each budget B, the population of the last completed generation whose
    cumulative unique-evaluation count is <= B (final population at budget B)."""
    def __init__(self, ev, budgets):
        super().__init__(); self.ev = ev; self.budgets = budgets; self.snap = {B: None for B in budgets}
        self.n_gen = 0
    def notify(self, algorithm):
        self.n_gen += 1
        n = self.ev.n_unique; c = algorithm.pop.get('cfg')
        if c is None: return
        c = np.asarray(c).astype(int).ravel()
        for B in self.budgets:
            if n <= B: self.snap[B] = c.copy()

def operators(enc, s):
    if enc == 'E2':
        return dict(sampling=FloatRandomSampling(), crossover=SBX(prob=0.9, eta=s['eta_c']), mutation=PM(eta=s['eta_m']))
    return dict(sampling=IntegerRandomSampling(),
                crossover=SBX(prob=0.9, eta=s['eta_c'], vtype=float, repair=RoundingRepair()),
                mutation=PM(eta=s['eta_m'], vtype=float, repair=RoundingRepair()))

def ref_dirs(k):
    # das-dennis: k=2 -> 50 directions; k=3 -> 55 directions (H=9; closest das-dennis set to 50)
    return get_reference_directions('das-dennis', k, n_partitions=POP - 1 if k == 2 else 9)

def make_alg(alg, enc, inst, ev, seed, setting):
    s = GRID[setting]; kw = operators(enc, s)
    if enc == 'E1R': kw['repair'] = LoopRepair(inst, ev, seed)
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.algorithms.moo.spea2 import SPEA2
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.algorithms.moo.age import AGEMOEA
    rd = ref_dirs(inst.k)
    if alg == 'NSGA2': return NSGA2(pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'NSGA3': return NSGA3(ref_dirs=rd, pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'SPEA2':
        # fresh survival object per run: pymoo 0.6.2 uses ONE module-level SPEA2Survival(normalize=True) as the
        # default argument, whose HyperplaneNormalization state (ideal/nadir) would leak across runs in a process
        from pymoo.algorithms.moo.spea2 import SPEA2Survival
        return SPEA2(pop_size=POP, eliminate_duplicates=True, survival=SPEA2Survival(normalize=True), **kw)
    if alg == 'MOEAD': return MOEAD(ref_dirs=rd, n_neighbors=s['T'], prob_neighbor_mating=0.9, **kw)
    if alg == 'SMSEMOA': return SMSEMOA(pop_size=POP, eliminate_duplicates=True, **kw)
    if alg == 'AGEMOEA': return AGEMOEA(pop_size=POP, eliminate_duplicates=True, **kw)
    raise ValueError(alg)

# ------------------------------------------------------------------ baselines
def random_search(inst, enc, ev, seed, Bmax, raw_cap, snap):
    """Uniform genotypes in batches of 50; 'final population' = last batch."""
    rng = np.random.default_rng(seed); prob = DNRProblem(inst, enc, ev); fd = inst.fd
    rep = LoopRepair(inst, ev, seed) if enc == 'E1R' else None
    while ev.n_unique < Bmax and ev.n_raw < raw_cap:
        if enc == 'E2': X = rng.random((POP, fd.L))
        else:
            X = rng.integers(0, fd.sizes, size=(POP, fd.m)).astype(float)
            if rep is not None: X = rep._do(None, X)
        out = {}; prob._evaluate(X, out)
        n = ev.n_unique
        for B in snap.budgets:
            if n <= B: snap.snap[B] = out['cfg'].astype(int)

def pareto_local_search(inst, ev, seed, Bmax, raw_cap):
    """PLS (Paquete et al. 2004), branch-exchange moves, random-key restarts; evaluates through
    the same cache as every other algorithm (identical to run-1 behaviour, which memoised)."""
    fd = inst.fd; rng = np.random.default_rng(seed); arch = {}
    def add(cfg):
        if not fd.feas[cfg]: return
        cand = list(arch.keys()) + [cfg]
        nd = nondominated_mask_small(inst.F[cand])
        if not nd[-1]: return
        new = {c: arch.get(c, False) for c, keep in zip(cand, nd) if keep}
        arch.clear(); arch.update(new)
    while ev.n_unique < Bmax and ev.n_raw < raw_cap:
        unexpl = [c for c, ex in arch.items() if not ex]
        if not unexpl:
            c0 = fd.kruskal_cfg(rng.random(fd.L))
            seen = c0 in ev.cache
            ev.lookup(c0)
            if c0 not in arch: add(c0)
            unexpl = [c for c, ex in arch.items() if not ex]
            if not unexpl: continue
        c = unexpl[rng.integers(len(unexpl))]
        nb = fd.neighbours(fd.opens[c].tolist()); rng.shuffle(nb)
        for o in nb:
            if ev.n_unique >= Bmax: break
            cn = fd.key2cfg[sum(1 << kk for kk in o)]
            if cn in ev.cache: continue
            ev.lookup(cn); add(cn)
        if c in arch: arch[c] = True

# ------------------------------------------------------------------ metrics
def set_metrics(inst, cfgs):
    """metrics of a set of configurations (non-dominated filter applied)."""
    cfgs = np.asarray([c for c in np.asarray(cfgs).ravel() if c >= 0 and inst.fd.feas[c]], int)
    if len(cfgs) == 0:
        return dict(hv_ratio=0.0, igd_plus=np.inf, gd=np.inf, frac_found=0.0, n_found=0, size=0)
    F = np.unique(inst.F[cfgs], axis=0); F = F[nondominated_mask_small(F)]
    A = inst.norm(F); Z = inst.PFn
    d = np.maximum(A[None, :, :] - Z[:, None, :], 0.0)
    igdp = np.sqrt((d ** 2).sum(2)).min(1).mean()
    gd = np.sqrt(((A[:, None, :] - Z[None, :, :]) ** 2).sum(2)).min(1).mean()
    vids = set(int(inst.vec_id[c]) for c in cfgs if inst.vec_id[c] >= 0)
    return dict(hv_ratio=hv(A) / inst.hv_exact, igd_plus=igdp, gd=gd, frac_found=len(vids) / len(inst.PF),
                n_found=len(vids), size=len(F))

def metrics_from_log(inst, log, raw_at, budgets):
    log = np.asarray(log, int); Bmax = max(budgets); nPF = len(inst.PF)
    arch = np.empty((0, inst.k)); found = np.zeros(nPF, bool)
    hvr = 0.0; curve = []; e99 = np.nan; e100 = np.nan; res = {}
    for t in range(Bmax):
        c = log[t] if t < len(log) else -1
        if c >= 0:
            if inst.vec_id[c] >= 0 and not found[inst.vec_id[c]]:
                found[inst.vec_id[c]] = True
                if np.isnan(e100) and found.all(): e100 = t + 1
            f = inst.F[c]
            if not (len(arch) and np.any(np.all(arch <= f, 1))):
                keep = ~np.all(f <= arch, 1)
                arch = np.vstack([arch[keep], f])
                hvr = hv(inst.norm(arch)) / inst.hv_exact
                if np.isnan(e99) and hvr >= 0.99 - 1e-12: e99 = t + 1
        n = t + 1
        if n % CKPT == 0: curve.append((n, hvr, found.mean()))
        if n in budgets:
            A = inst.norm(arch); Z = inst.PFn
            d = np.maximum(A[None, :, :] - Z[:, None, :], 0.0)
            nn = min(n, len(log)); lg = log[:nn]
            res[n] = dict(hv_ratio=hvr, igd_plus=np.sqrt((d ** 2).sum(2)).min(1).mean(),
                          gd=np.sqrt(((A[:, None, :] - Z[None, :, :]) ** 2).sum(2)).min(1).mean(),
                          frac_found=found.mean(), n_found=int(found.sum()), archive_size=len(arch),
                          found_bits=''.join('1' if x else '0' for x in found),
                          n_unique_evals=int(nn), budget_spent=bool(nn >= n), n_infeasible_evals=int((lg < 0).sum()),
                          n_raw_evals=int(raw_at[nn - 1]) if nn > 0 else 0,
                          evals_to_99hv=e99, evals_to_full_front=e100)
    return res, curve

# ------------------------------------------------------------------ one run
def one_run(args):
    """args = (instance, alg, enc, setting, seed). Returns (rows, curve rows)."""
    ikey, alg, enc, setting, seed = args
    inst = get_inst(ikey); bs = inst.budgets; Bmax = max(bs); cap = RAW_CAP_FACTOR * Bmax
    s = GRID.get(setting, GRID['S1'])
    ev = Evaluator(inst, scale=s['scale'] if alg in MOEAS else False)
    snap = PopSnap(ev, bs)
    t0 = time.process_time(); w0 = time.time()
    if alg == 'RS': random_search(inst, enc, ev, seed, Bmax, cap, snap)
    elif alg == 'PLS': pareto_local_search(inst, ev, seed, Bmax, cap)
    else:
        a = make_alg(alg, enc, inst, ev, seed, setting)
        minimize(DNRProblem(inst, enc, ev), a, UniqueTermination(ev, Bmax, cap), seed=seed,
                 verbose=False, copy_algorithm=False, copy_termination=False, callback=snap)
    cpu = time.process_time() - t0; wall = time.time() - w0
    res, curve = metrics_from_log(inst, ev.log[:Bmax], ev.raw_at[:Bmax], bs)
    rows = []
    for B, r in res.items():
        if alg == 'PLS':
            pm = dict(hv_ratio=r['hv_ratio'], igd_plus=r['igd_plus'], gd=r['gd'], frac_found=r['frac_found'], size=r['archive_size'])
            pop_def = 'archive'
        else:
            pm = set_metrics(inst, snap.snap[B] if snap.snap[B] is not None else [])
            pop_def = 'last_batch' if alg == 'RS' else 'population'
        rows.append(dict(instance=ikey, feeder=inst.spec['feeder'], alg=alg, enc=enc, setting=setting, seed=seed,
                         budget=B, budget_level='small' if B == bs[0] else 'large', **r,
                         pop_hv_ratio=pm['hv_ratio'], pop_igd_plus=pm['igd_plus'], pop_gd=pm['gd'],
                         pop_frac_found=pm['frac_found'], pop_size_nd=pm['size'], pop_definition=pop_def,
                         repair_checks=ev.n_repair_checks, n_raw_total=ev.n_raw, n_unique_total=ev.n_unique,
                         hit_raw_cap=bool(ev.n_raw >= cap and ev.n_unique < Bmax), n_gen=snap.n_gen,
                         cpu_s_full_run=cpu, wall_s_full_run=wall))
    cur = [dict(instance=ikey, alg=alg, enc=enc, setting=setting, seed=seed, unique_evals=n, hv_ratio=h, frac_found=ff)
           for n, h, ff in curve]
    return rows, cur

def write_csv(df, path):
    df.to_csv(path, index=False)
