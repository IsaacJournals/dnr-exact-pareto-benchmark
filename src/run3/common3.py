"""Run-3 shared code. Re-uses the run-2 modules (src/run2/common2.py) WITHOUT modifying them.

What is new with respect to run 2
 * every run stores its full unique-evaluation log (configuration ids in evaluation order), the raw
   look-up count at each unique evaluation, and the final population at every checkpoint budget
   (<cache>/<part>/<instance>/<run>.npz). Archives at any budget, pooled references, raw-accounting
   prefixes and yield curves are recomputed from these files (run-2 archives were not saved).
 * checkpoint budgets below the run-2 small budget (200, 500, 1000, 2000 unique evaluations).
 * encodings for the mechanism tests (part P2):
     E2D  random keys + tree-level duplicate filtering: an offspring whose decoded tree is already in the
          run's own cache (or earlier in the same batch) is re-mutated (polynomial mutation, same eta and
          per-gene probability, at least one gene) up to DUP_TRIES times; after that it is kept.
     E2N  random keys on the non-bridge branches only (36 / 57 keys instead of 37 / 73). Bridges are
          always closed by Kruskal whatever their key, so E2N decodes identically to E2 and only removes
          neutral dimensions (dimension-reduced control).
     E2DN E2N + duplicate filtering.
     E2M  E2 with per-gene mutation probability 1/m (= 0.2, the per-gene probability E1R uses).
     E1RD E1R (loop genes + repair) + the same duplicate filtering.
 * raw look-up cap modes (part P3): x5 (run 2), x20, none (no look-up cap; a run ends at the unique
   budget, or when STALL_RAW consecutive raw look-ups bring no new configuration, or at the safety
   ceiling NONE_SAFETY x budget raw look-ups; both reported).
 * an equal tuning grid with population size and mutation rate (part P4).
Switch: RUN3_SMOKE=1 -> 2 seeds, tiny budgets, outputs in results/run3_smoke/, cache in cache_run3_smoke/.
"""
import os, sys, time, pickle, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.dirname(HERE); ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, 'run2'))
import common2 as C2          # noqa: E402  (run-2 code, imported unchanged)
import core                   # noqa: E402
from pareto import round_obj, nondominated_mask_small, nondominated_unique  # noqa: E402

SMOKE = os.environ.get('RUN3_SMOKE', '0') == '1'
TAG = 'run3_smoke' if SMOKE else 'run3'
OUTROOT = os.environ.get('PARETO_OUT', ROOT)
RES = os.path.join(OUTROOT, 'results', TAG) + '/'
LOG = os.path.join(OUTROOT, 'logs', TAG) + '/'
CACHE = os.path.join(ROOT, 'cache_' + TAG) + '/'
RUN1 = os.path.join(ROOT, 'results') + '/'
RUN2 = os.path.join(ROOT, 'results', 'run2') + '/'
for _d in (RES, LOG, CACHE):
    os.makedirs(_d, exist_ok=True)

INSTANCES = C2.INSTANCES
BI6 = C2.BI6
ALL7 = ['33-R0', '69-R0', '33-R1', '33-R2', '69-R1', '69-R2', '69-R0-F3']
MOEAS = C2.MOEAS
SEEDS = [0, 1] if SMOKE else list(range(30))
TUNE_SEEDS = [100, 101] if SMOKE else list(range(100, 110))
FULLB = os.environ.get('RUN3_FULLBUDGET', '0') == '1'   # used by the smoke determinism gate only
BUDGETS = {'33': (200, 500), '69': (300, 800)} if (SMOKE and not FULLB) else dict(C2.BUDGETS)
LOW = [100] if (SMOKE and not FULLB) else [200, 500, 1000, 2000]

CAP = {'x5': 5, 'x20': 20, 'none': None}
NONE_SAFETY = 50            # 'none': safety ceiling 50 x large budget raw look-ups (reported)
STALL_RAW = 2500            # 'none': stop after 2,500 consecutive raw look-ups with no new configuration (= 50 generations of 50)
DUP_TRIES = 50

def checkpoints(feeder):
    bs = BUDGETS[feeder]
    return tuple(sorted(set([b for b in LOW if b < bs[1]] + list(bs))))

# ------------------------------------------------------------------ settings
GRID3 = dict(C2.GRID)          # S1, S2, S3, S2T10, S3T10 (run 2), pop 50, default PM per-gene probability 1/n
for pop in (50, 100):
    for (ec, em) in ((15, 20), (5, 5)):
        for pm in (1, 3):
            GRID3[f'G_p{pop}_e{ec}_m{pm}'] = dict(scale=True, eta_c=ec, eta_m=em, T=20, pop=pop, pm=pm)
TUNE_GRID = [k for k in GRID3 if k.startswith('G_')]      # 8 settings, identical for every MOEA

def run2_settings():
    ch = pd.read_csv(RUN2 + 'tuning_choice.csv')
    return {(r.alg, r.enc): r.chosen_setting for r in ch.itertuples()}

def base_enc(enc):
    return 'E2' if enc.startswith('E2') else ('E1P' if enc == 'E1P' else 'E1R')

# ------------------------------------------------------------------ problem with extra encodings
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.termination import Termination
from pymoo.operators.mutation.pm import PM, mut_pm
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling, FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize

_NB = {}
def nonbridge(fd):
    if fd.name not in _NB:
        _NB[fd.name] = np.where(core.fundamental_cycle_matrix(fd.d).any(0))[0]
    return _NB[fd.name]

class DNRProblem3(C2.DNRProblem):
    """C2.DNRProblem for E1R/E1P/E2 (identical behaviour); extra encodings via enc3."""
    def __init__(self, inst, enc, ev):
        self.enc3 = enc
        if enc in ('E2N', 'E2DN'):
            self.inst, self.enc, self.ev = inst, 'E2', ev
            self.nb = nonbridge(inst.fd)
            Problem.__init__(self, n_var=len(self.nb), n_obj=inst.k, xl=0.0, xu=1.0)
        else:
            super().__init__(inst, base_enc(enc), ev)
        self.memo = {}
    def full_keys(self, x):
        if self.enc3 in ('E2N', 'E2DN'):
            k = np.full(self.inst.fd.L, -1.0); k[self.nb] = x; return k
        return x
    def decode_one(self, x):
        b = x.tobytes(); c = self.memo.get(b)
        if c is None:
            c = self.inst.fd.kruskal_cfg(self.full_keys(x)); self.memo[b] = c
        return c
    def decode(self, X):
        if self.enc != 'E2':
            return super().decode(X)
        cfgs = np.array([self.decode_one(np.asarray(x, float)) for x in X])
        if len(self.memo) > 20000: self.memo.clear()
        return cfgs, None, None

class DupKeyRepair(Repair):
    """Tree-level duplicate filtering for random keys (E2D, E2DN)."""
    def __init__(self, ev, seed, eta_m, prob_var):
        super().__init__(); self.ev = ev; self.eta = eta_m; self.pv = prob_var
        self.rng = np.random.default_rng(20_000 + seed)
    def _do(self, problem, X, **kw):
        X = np.asarray(X, float).copy(); ev = self.ev; seen = set()
        pv = self.pv if self.pv is not None else min(0.5, 1.0 / problem.n_var)
        for i in range(len(X)):
            c = problem.decode_one(X[i]); ev.n_dup_checks += 1; t = 0
            if c in ev.cache or c in seen:
                ev.n_dup_offspring += 1
                while (c in ev.cache or c in seen) and t < DUP_TRIES:
                    X[i] = mut_pm(X[i:i + 1], problem.xl, problem.xu, np.array([self.eta]), np.array([pv]),
                                  at_least_once=True, random_state=self.rng)[0]
                    c = problem.decode_one(X[i]); ev.n_dup_checks += 1; t += 1
                if c in ev.cache or c in seen: ev.n_dup_failed += 1
            seen.add(c)
        return X

class DupLoopRepair(C2.LoopRepair):
    """E1R repair + tree-level duplicate filtering (E1RD)."""
    def __init__(self, inst, ev, seed, eta_m):
        super().__init__(inst, ev, seed); self.eta = eta_m; self.rng2 = np.random.default_rng(20_000 + seed)
    def _do(self, problem, X, **kw):
        X = super()._do(problem, X).astype(np.int64); fd = self.inst.fd; ev = self.ev; seen = set()
        xl = np.zeros(fd.m); xu = fd.sizes - 1.0; pv = 1.0 / fd.m
        for i in range(len(X)):
            c = int(fd.e1_cfg[fd.e1_index(X[i][None])[0]]); ev.n_dup_checks += 1; t = 0
            if c in ev.cache or c in seen:
                ev.n_dup_offspring += 1
                while (c in ev.cache or c in seen) and t < DUP_TRIES:
                    y = mut_pm(X[i:i + 1].astype(float), xl, xu, np.array([self.eta]), np.array([pv]),
                               at_least_once=True, random_state=self.rng2)
                    y = np.clip(np.rint(y), 0, fd.sizes - 1)
                    X[i] = super()._do(problem, y)[0].astype(np.int64)
                    c = int(fd.e1_cfg[fd.e1_index(X[i][None])[0]]); ev.n_dup_checks += 1; t += 1
                if c in ev.cache or c in seen: ev.n_dup_failed += 1
            seen.add(c)
        return X.astype(float)

class Termination3(Termination):
    """Unique-budget termination with cap mode; 'none' = no look-up cap but stall rule + safety ceiling."""
    def __init__(self, ev, B, cap_mode):
        super().__init__(); self.ev = ev; self.B = B; self.mode = cap_mode
        self.cap = CAP[cap_mode] * B if CAP[cap_mode] else NONE_SAFETY * B
    def _update(self, algorithm):
        ev = self.ev
        if ev.n_raw >= self.cap: return 1.0
        if self.mode == 'none':
            last = ev.raw_at[-1] if ev.raw_at else 0
            if ev.n_raw - last >= STALL_RAW: return 1.0
        return min(1.0, ev.n_unique / self.B)

def ref_dirs(k, pop):
    if k == 2: return get_reference_directions('das-dennis', 2, n_partitions=pop - 1)
    return get_reference_directions('das-dennis', 3, n_partitions=9 if pop == 50 else 12)

def make_alg3(alg, enc, inst, ev, seed, setting):
    """Same construction as common2.make_alg for pop 50 / default mutation (identity checked by gate G1)."""
    s = GRID3[setting]; pop = s.get('pop', 50); pmm = s.get('pm', 1)
    be = base_enc(enc); fd = inst.fd
    n_var = len(nonbridge(fd)) if enc in ('E2N', 'E2DN') else (fd.L if be == 'E2' else fd.m)
    pv = None
    if enc == 'E2M': pv = 1.0 / fd.m
    elif pmm != 1: pv = min(0.5, pmm / n_var)
    mkw = dict(eta=s['eta_m']) if pv is None else dict(eta=s['eta_m'], prob_var=pv)
    if be == 'E2':
        kw = dict(sampling=FloatRandomSampling(), crossover=SBX(prob=0.9, eta=s['eta_c']), mutation=PM(**mkw))
    else:
        kw = dict(sampling=IntegerRandomSampling(), crossover=SBX(prob=0.9, eta=s['eta_c'], vtype=float, repair=RoundingRepair()),
                  mutation=PM(vtype=float, repair=RoundingRepair(), **mkw))
    if enc == 'E1R': kw['repair'] = C2.LoopRepair(inst, ev, seed)
    elif enc == 'E1RD': kw['repair'] = DupLoopRepair(inst, ev, seed, s['eta_m'])
    elif enc in ('E2D', 'E2DN'): kw['repair'] = DupKeyRepair(ev, seed, s['eta_m'], pv)
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.algorithms.moo.spea2 import SPEA2, SPEA2Survival
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.algorithms.moo.age import AGEMOEA
    rd = ref_dirs(inst.k, pop)
    if alg == 'NSGA2': return NSGA2(pop_size=pop, eliminate_duplicates=True, **kw)
    if alg == 'NSGA3': return NSGA3(ref_dirs=rd, pop_size=pop, eliminate_duplicates=True, **kw)
    if alg == 'SPEA2': return SPEA2(pop_size=pop, eliminate_duplicates=True, survival=SPEA2Survival(normalize=True), **kw)
    if alg == 'MOEAD': return MOEAD(ref_dirs=rd, n_neighbors=s['T'], prob_neighbor_mating=0.9, **kw)
    if alg == 'SMSEMOA': return SMSEMOA(pop_size=pop, eliminate_duplicates=True, **kw)
    if alg == 'AGEMOEA': return AGEMOEA(pop_size=pop, eliminate_duplicates=True, **kw)
    raise ValueError(alg)

# ------------------------------------------------------------------ one run
def task_id(t):
    part, ik, alg, enc, st, seed, cap = t
    return f'{alg}_{enc}_{st}_{cap}_{seed}'

def art_path(t):
    d = os.path.join(CACHE, t[0], t[1]); os.makedirs(d, exist_ok=True)
    return os.path.join(d, task_id(t))

def one_run3(t):
    """t = (part, instance, alg, enc, setting, seed, cap_mode). Returns metric rows (one per checkpoint);
    writes <art>.npz (log, raw-look-up deltas, final populations)."""
    part, ikey, alg, enc, setting, seed, cap_mode = t
    inst = C2.get_inst(ikey); feeder = inst.spec['feeder']
    bs = BUDGETS[feeder]; cks = checkpoints(feeder); Bmax = bs[1]
    s = GRID3.get(setting, GRID3['S1'])
    ev = C2.Evaluator(inst, scale=s['scale'] if alg in MOEAS else False)
    ev.n_dup_checks = 0; ev.n_dup_offspring = 0; ev.n_dup_failed = 0
    snap = C2.PopSnap(ev, cks)
    term = Termination3(ev, Bmax, cap_mode)
    t0 = time.process_time(); w0 = time.time()
    if alg == 'RS': C2.random_search(inst, enc, ev, seed, Bmax, term.cap, snap)
    elif alg == 'PLS': C2.pareto_local_search(inst, ev, seed, Bmax, term.cap)
    else:
        a = make_alg3(alg, enc, inst, ev, seed, setting)
        minimize(DNRProblem3(inst, enc, ev), a, term, seed=seed, verbose=False,
                 copy_algorithm=False, copy_termination=False, callback=snap)
    cpu = time.process_time() - t0; wall = time.time() - w0
    res, _ = C2.metrics_from_log(inst, ev.log[:Bmax], ev.raw_at[:Bmax], cks)
    stalled = bool(cap_mode == 'none' and ev.n_unique < Bmax and ev.n_raw < term.cap)
    rows = []
    for B, r in res.items():
        if alg == 'PLS':
            pm = dict(hv_ratio=r['hv_ratio'], igd_plus=r['igd_plus'], gd=r['gd'], frac_found=r['frac_found'], size=r['archive_size'])
            pdef = 'archive'
        else:
            pm = C2.set_metrics(inst, snap.snap[B] if snap.snap[B] is not None else [])
            pdef = 'last_batch' if alg == 'RS' else 'population'
        pmf = C2.set_metrics(inst, snap.snap[B]) if (alg != 'PLS' and snap.snap[B] is not None) else None
        rows.append(dict(part=part, instance=ikey, feeder=feeder, alg=alg, enc=enc, variant=f'{alg}-{enc}', setting=setting,
                         seed=seed, cap_mode=cap_mode, budget=B,
                         budget_level='small' if B == bs[0] else ('large' if B == bs[1] else 'low'), **r,
                         pop_hv_ratio=pm['hv_ratio'], pop_igd_plus=pm['igd_plus'], pop_gd=pm['gd'],
                         pop_frac_found=pm['frac_found'], pop_size_nd=pm['size'], pop_definition=pdef,
                         repair_checks=ev.n_repair_checks, dup_checks=ev.n_dup_checks, dup_offspring=ev.n_dup_offspring,
                         dup_failed=ev.n_dup_failed, n_raw_total=ev.n_raw, n_unique_total=ev.n_unique,
                         hit_raw_cap=bool(ev.n_raw >= term.cap and ev.n_unique < Bmax), stalled=stalled,
                         n_gen=snap.n_gen, cpu_s_full_run=cpu, wall_s_full_run=wall))
    p = art_path(t)
    pops = {f'pop_{B}': (np.asarray(snap.snap[B], np.int32) if snap.snap[B] is not None else np.zeros(0, np.int32)) for B in cks}
    raw = np.asarray(ev.raw_at, np.int64)
    np.savez_compressed(p + '.tmp.npz', log=np.asarray(ev.log, np.int32),
                        raw_delta=np.diff(raw, prepend=0).astype(np.int32), **pops)
    os.replace(p + '.tmp.npz', p + '.npz')
    return rows

def _run_store(t):
    p = art_path(t) + '.pkl'
    try:
        rows = one_run3(t)
    except Exception as e:      # a failing run is recorded, never silently dropped
        rows = [dict(part=t[0], instance=t[1], alg=t[2], enc=t[3], setting=t[4], seed=t[5], cap_mode=t[6], error=repr(e))]
    with open(p + '.tmp', 'wb') as f: pickle.dump(rows, f)
    os.replace(p + '.tmp', p)
    return t, rows

def est_cost(t):
    part, ik, alg, enc, st, seed, cap = t
    w = {'MOEAD': 3, 'AGEMOEA': 2, 'SPEA2': 1.5}.get(alg, 1) * (3 if INSTANCES[ik]['feeder'] == '69' else 1)
    w *= {'x5': 1, 'x20': 4, 'none': 6}[cap]
    if alg in ('RS', 'PLS'): w = 0.2
    return w

def run_tasks(part, tasks, nproc, log_every=25):
    """Resumable: a task whose <art>.pkl exists is not recomputed. Returns DataFrame of all rows."""
    from multiprocessing import Pool
    todo = [t for t in tasks if not os.path.exists(art_path(t) + '.pkl')]
    for ik in sorted(set(t[1] for t in tasks)): C2.get_inst(ik); nonbridge(C2.get_inst(ik).fd)
    print(f'[{part}] tasks {len(tasks)}, to do {len(todo)}', flush=True)
    todo.sort(key=lambda t: -est_cost(t)); t0 = time.time()
    if todo:
        with Pool(nproc) as pool:
            for i, (t, rows) in enumerate(pool.imap_unordered(_run_store, todo, chunksize=1)):
                if i % log_every == 0 or i == len(todo) - 1:
                    r = rows[-1]
                    print(f'[{part}] {i+1}/{len(todo)} {time.time()-t0:.0f}s {task_id(t)} {t[1]} '
                          f'frac {r.get("frac_found", float("nan")):.3f} uniq {r.get("n_unique_total")} raw {r.get("n_raw_total")}', flush=True)
    rows = []
    for t in tasks:
        with open(art_path(t) + '.pkl', 'rb') as f: rows += pickle.load(f)
    df = pd.DataFrame(rows)
    if 'error' in df and df['error'].notna().any():
        print(f'[{part}] ERRORS in {int(df.error.notna().sum())} runs', flush=True)
    return df

def load_art(t):
    z = np.load(art_path(t) + '.npz')
    out = {k: z[k] for k in z.files}
    out['raw_at'] = np.cumsum(out.pop('raw_delta').astype(np.int64))
    return out

# ------------------------------------------------------------------ variant lists
def run2_variants(ikey):
    """the run-2 benchmark variants of an instance, with the run-2 tuned settings."""
    st = run2_settings()
    encs = C2.ENCS if INSTANCES[ikey]['primary'] else ['E1R', 'E2']
    V = [(a, e, st[(a, e)]) for a in MOEAS for e in encs]
    V += [('RS', e, '-') for e in encs] + [('PLS', 'tree', '-')]
    return V

def smoke_filter(V):
    keep = {('NSGA2', 'E1R'), ('NSGA2', 'E2'), ('MOEAD', 'E2'), ('SPEA2', 'E1P'), ('RS', 'E2'), ('PLS', 'tree')}
    return [v for v in V if (v[0], v[1]) in keep] if SMOKE else V

def write_csv(df, name):
    df.to_csv(RES + name, index=False)
    return RES + name

def wilson(k, n, z=1.959963984540054):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

def newcombe_diff(k1, n1, k2, n2):
    """Newcombe hybrid score CI for p1 - p2 (method 10)."""
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
