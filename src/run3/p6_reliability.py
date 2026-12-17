"""Run 3, P6: reliability-parameter sensitivity of the exact fronts (no optimisation runs; the enumeration,
power flow and topology are cached, only the reliability objective is recomputed).
Model (results/MODEL_SPEC.md): U_i = sw * Lambda + sum_b lam_b (rep - sw) D[b, i]; ENS = sum_i P_i U_i;
SAIDI = sum_i N_i U_i / sum_i N_i, with D[b, i] = 1 if bus i is downstream of closed branch b.
Precomputed once per feeder for every radial configuration: downstream matrix D (bit-packed), downstream load
W = D P, and the back-feed flag Rb[b] = 1 if some open (tie) branch has exactly one end in the subtree below b.
Back-feed variant (new, answers the 'no back-feed' criticism): customers below a faulted branch are restored at
sw through a normally-open branch when Rb = 1 (no capacity or voltage check), otherwise at rep:
ENS_bf = sw * Ltot * Lambda + sum_b lam_b (rep - sw) W_b (1 - Rb_b).
Designs: (i) Latin hypercube, N_LHS parameter sets (scipy qmc, seed 2027) over
   lam_lo [0.05, 0.20] f/yr, lam_hi/lam_lo [1, 8], shape mix alpha [0, 1] (0 = linear in |Z| as R0,
   1 = proportional to R as R2, same mean), repair time [3, 12] h, switching time [0.25, 2] h,
   log10(kW per customer) [log10 2, 3] (N_i = max(1, round(P_i / c)) for load buses);
 (ii) one-factor-at-a-time around R0 (7 levels per factor over the same ranges);
 (iii) the named sets R0, R1, R2 with and without back-feed.
Per parameter set, feeder, objective set (F2E loss-ENS, F2S loss-SAIDI) and model (nobf, bf): front vectors and
configurations, share of the feasible set, Jaccard (configurations) with the R0 front of the same objective set
and model, Spearman loss vs reliability, all front Vmin >= 0.90, loss span. Configurations' membership frequency.
Gate G6: R0, R1, R2 (no back-feed) recomputed here reproduce the stored ENS/SAIDI and the run-1 fronts.
Usage: python p6_reliability.py nproc"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from scipy.stats import qmc
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C
core = C.core
from pareto import round_obj, nondominated_unique

N_LHS = 5 if C.SMOKE else 200
CHUNK = 2000
FACT = ['lam_lo', 'lam_ratio', 'alpha', 'rep', 'sw', 'log10_kw_per_cust']
LO = np.array([0.05, 1.0, 0.0, 3.0, 0.25, np.log10(2.0)]); HI = np.array([0.20, 8.0, 1.0, 12.0, 2.0, 3.0])
R0EQ = dict(lam_lo=0.1, lam_ratio=4.0, alpha=0.0, rep=6.0, sw=1.0, log10_kw_per_cust=1.0)

def _pre(args):
    name, opens = args
    d = core.load_feeder(name); L = d['L']; S0 = d['S0']
    nonroot = [v for v in d['nodes'] if v != S0]; col = {v: i for i, v in enumerate(nonroot)}; n1 = len(nonroot)
    Bn = len(opens)
    cm = np.ones((Bn, L), bool); cm[np.arange(Bn)[:, None], opens] = False
    closed = np.nonzero(cm)[1].reshape(Bn, n1)
    A = np.zeros((Bn, n1, n1)); bi = np.arange(Bn)[:, None]; ri = np.arange(n1)[None, :]
    fcol = np.vectorize(lambda v: col.get(v, -1))(d['fb'][closed]); tcol = np.vectorize(lambda v: col.get(v, -1))(d['tb'][closed])
    mf = fcol >= 0; mt = tcol >= 0
    A[np.broadcast_to(bi, fcol.shape)[mf], np.broadcast_to(ri, fcol.shape)[mf], fcol[mf]] = 1.0
    A[np.broadcast_to(bi, tcol.shape)[mt], np.broadcast_to(ri, tcol.shape)[mt], tcol[mt]] = -1.0
    Dm = np.abs(np.rint(np.linalg.inv(A.transpose(0, 2, 1)))) > 0.5          # (B, branch, node)
    Pkw = (d['P'].real * d['base'] * 1000.0)[nonroot]
    W = Dm.astype(float) @ Pkw
    # back-feed flag: an open branch with exactly one end inside the subtree below closed branch k
    Rb = np.zeros((Bn, n1), bool)
    for j in range(opens.shape[1]):
        e = opens[:, j]; u = np.vectorize(lambda v: col.get(v, -1))(d['fb'][e]); w = np.vectorize(lambda v: col.get(v, -1))(d['tb'][e])
        iu = np.where(u[:, None] >= 0, Dm[np.arange(Bn)[:, None], np.arange(n1)[None, :], np.maximum(u, 0)[:, None]], False)
        iw = np.where(w[:, None] >= 0, Dm[np.arange(Bn)[:, None], np.arange(n1)[None, :], np.maximum(w, 0)[:, None]], False)
        Rb |= iu ^ iw
    return closed.astype(np.int16), W, np.packbits(Dm, axis=2), Rb

def precompute(name, nproc):
    # large (~0.5 GB for the 69-bus feeder), recomputable in minutes: kept on LOCAL disk (the project mount
    # refuses files of this size); override with RUN3_LOCAL_CACHE
    loc = os.environ.get('RUN3_LOCAL_CACHE', '/tmp/pareto_run3_cache/') + C.TAG + '/'; os.makedirs(loc, exist_ok=True)
    f = loc + f'p6_topology_{name}.npz'
    if os.path.exists(f):
        z = np.load(f); return {k: z[k] for k in z.files}
    df = pd.read_parquet(C.RUN1 + f'configs_{name}.parquet'); d = core.load_feeder(name); m = core.cyclomatic(d)
    opens = df[[f'open{j+1}' for j in range(m)]].to_numpy().astype(np.int64) - 1
    jobs = [(name, opens[i:i + CHUNK]) for i in range(0, len(opens), CHUNK)]
    with Pool(nproc) as p: res = p.map(_pre, jobs)
    out = dict(closed=np.concatenate([r[0] for r in res]), W=np.concatenate([r[1] for r in res]),
               Dbits=np.concatenate([r[2] for r in res]), Rb=np.concatenate([r[3] for r in res]))
    np.savez(f + '.tmp.npz', **out); os.replace(f + '.tmp.npz', f)
    return out

class Feeder6:
    def __init__(self, name, nproc):
        self.name = name; self.d = d = core.load_feeder(name); self.T = precompute(name, nproc)
        self.df = pd.read_parquet(C.RUN1 + f'configs_{name}.parquet'); self.feas = self.df.conv.to_numpy()
        S0 = d['S0']; self.nonroot = [v for v in d['nodes'] if v != S0]
        self.Pkw_full = d['P'].real * d['base'] * 1000.0; self.Pn = self.Pkw_full[self.nonroot]; self.Ltot = self.Pn.sum()
        self.n1 = len(self.nonroot)
        self.loss = round_obj('loss_kw', self.df.loss_kw.to_numpy())
        self.zab = np.abs(d['z']); self.r = d['rpu']
    def lam_from(self, p):
        lo, hi = p['lam_lo'], p['lam_lo'] * p['lam_ratio']
        z = self.zab; zl = lo + (hi - lo) * (z - z.min()) / max(z.max() - z.min(), 1e-300)
        rp = self.r / self.r.mean() * zl.mean()
        return (1 - p['alpha']) * zl + p['alpha'] * rp
    def cust_from(self, p):
        c = 10 ** p['log10_kw_per_cust']
        return np.where(self.Pn > 0, np.maximum(1, np.round(self.Pn / c)), 0.0)
    def indices(self, lam, rep, sw, N, backfeed):
        T = self.T; lc = lam[T['closed']]; Lam = lc.sum(1); fac = (1.0 - T['Rb']) if backfeed else 1.0
        ens = sw * self.Ltot * Lam + (rep - sw) * (lc * T['W'] * fac).sum(1)
        DN = np.empty(T['W'].shape, np.float64); N32 = N.astype(np.float32)    # integer customer counts: exact in float32
        for i in range(0, len(DN), 5000):
            Dm = np.unpackbits(T['Dbits'][i:i + 5000], axis=2, count=self.n1).astype(np.float32)
            DN[i:i + 5000] = Dm @ N32
        saidi = (sw * N.sum() * Lam + (rep - sw) * (lc * DN * fac).sum(1)) / N.sum()
        return ens, saidi

def front(loss, rel, feas, relname):
    F = np.column_stack([loss[feas], round_obj(relname, rel[feas])])
    U, inv, nd = nondominated_unique(F); ids = np.where(feas)[0][nd[inv]]
    return int(nd.sum()), set(ids.tolist())

def evaluate(fd, label, p, lam, rep, sw, N, ref, rows, member):
    for bf in (False, True):
        ens, saidi = fd.indices(lam, rep, sw, N, bf)
        for objset, rel, nm in (('F2E', ens, 'ENS_x'), ('F2S', saidi, 'SAIDI_x')):
            nv, ids = front(fd.loss, rel, fd.feas, nm)
            key = (objset, bf); r0 = ref.get(key)
            sub = np.where(fd.feas)[0][::20]
            fr = fd.df.iloc[sorted(ids)]
            rows.append(dict(feeder=fd.name, label=label, backfeed=bf, objset=objset, **p, n_vectors=nv, n_configs=len(ids),
                             share_of_feasible_pct=100 * len(ids) / fd.feas.sum(),
                             jaccard_vs_R0=len(ids & r0) / len(ids | r0) if r0 else np.nan,
                             spearman_loss_rel=stats.spearmanr(fd.df.loss_kw.to_numpy()[sub], rel[sub]).statistic,
                             front_all_vmin_ge_090=bool((fr.vmin >= 0.90).all()),
                             minloss_on_front=bool(np.isclose(fr.loss_kw.min(), fd.df.loss_kw[fd.feas].min(), atol=1e-6, rtol=0)),
                             loss_span_pct=100 * (fr.loss_kw.max() - fr.loss_kw.min()) / fr.loss_kw.min()))
            if member is not None:
                for c in ids: member[(fd.name, objset, bf, c)] = member.get((fd.name, objset, bf, c), 0) + 1
            yield key, ids

def main(nproc):
    rows, oat, named, gate, member = [], [], [], [], {}
    sampler = qmc.LatinHypercube(d=len(FACT), seed=2027); U = sampler.random(N_LHS); X = LO + U * (HI - LO)
    tim = []
    for name in ('33', '69'):
        t0 = time.time(); fd = Feeder6(name, nproc); tim.append(dict(feeder=name, step='precompute_or_load', n=1, wall_s=time.time() - t0))
        # gate G6 + named sets
        ref = {}
        for R in ('R0', 'R1', 'R2'):
            lam, rep, sw, Pkw, N = core.rel_params(fd.d, R); Nn = N[fd.nonroot]
            ens, saidi = fd.indices(lam, rep[0], sw, Nn, False)
            st_e = fd.df[f'ENS_{R}'].to_numpy(); st_s = fd.df[f'SAIDI_{R}'].to_numpy()
            key = '' if R == 'R0' else f'_{R}'
            fe = pd.read_csv(C.RUN1 + f'front_{name}_F2E{key}_U.csv'); fs = pd.read_csv(C.RUN1 + f'front_{name}_F2S{key}_U.csv')
            _, ide = front(fd.loss, ens, fd.feas, 'ENS_x'); _, ids_ = front(fd.loss, saidi, fd.feas, 'SAIDI_x')
            gate.append(dict(feeder=name, rel_set=R, max_abs_dENS=float(np.abs(ens - st_e).max()), max_abs_dSAIDI=float(np.abs(saidi - st_s).max()),
                             F2E_front_identical=ide == set(fe.cfg_id), F2S_front_identical=ids_ == set(fs.cfg_id)))
            p = dict(lam_lo=np.nan, lam_ratio=np.nan, alpha=np.nan, rep=rep[0], sw=sw, log10_kw_per_cust=np.nan)
            for k_, ids in evaluate(fd, R, p, lam, rep[0], sw, Nn, ref if R != 'R0' else {}, named, None):
                if R == 'R0': ref[k_] = ids
        for j, x in enumerate(X):
            p = dict(zip(FACT, x)); lam = fd.lam_from(p)
            for _ in evaluate(fd, f'lhs{j}', p, lam, p['rep'], p['sw'], fd.cust_from(p), ref, rows, member): pass
        tim.append(dict(feeder=name, step='lhs_draws', n=N_LHS, wall_s=time.time() - t0 - tim[-1]['wall_s']))
        for fct, lo, hi in zip(FACT, LO, HI):
            for lv in np.linspace(lo, hi, 3 if C.SMOKE else 7):
                p = dict(R0EQ); p[fct] = lv
                for _ in evaluate(fd, f'oat_{fct}', p, fd.lam_from(p), p['rep'], p['sw'], fd.cust_from(p), ref, oat, None): pass
        print(name, 'done', flush=True)
    C.write_csv(pd.DataFrame(tim), 'p6_timing.csv')
    L = pd.DataFrame(rows); C.write_csv(L, 'p6_lhs_fronts.csv'); C.write_csv(pd.DataFrame(oat), 'p6_oat_fronts.csv')
    C.write_csv(pd.DataFrame(named), 'p6_named_sets_backfeed.csv'); G = pd.DataFrame(gate); C.write_csv(G, 'gate_G6_reliability.csv')
    M = pd.DataFrame([dict(feeder=k[0], objset=k[1], backfeed=k[2], cfg_id=k[3], n_draws_on_front=v, share=v / N_LHS) for k, v in member.items()])
    C.write_csv(M, 'p6_membership_frequency.csv')
    S = L.groupby(['feeder', 'objset', 'backfeed']).agg(n=('label', 'count'), vectors_min=('n_vectors', 'min'), vectors_med=('n_vectors', 'median'),
            vectors_max=('n_vectors', 'max'), configs_max=('n_configs', 'max'), jaccard_med=('jaccard_vs_R0', 'median'),
            jaccard_q10=('jaccard_vs_R0', lambda x: x.quantile(.1)), share_max_pct=('share_of_feasible_pct', 'max'),
            all_vmin_ge_090=('front_all_vmin_ge_090', 'mean'), spearman_min=('spearman_loss_rel', 'min')).reset_index()
    if len(M):
        S = S.merge(M[M.share >= 0.95].groupby(['feeder', 'objset', 'backfeed']).size().rename('n_configs_on_front_in_95pct_draws').reset_index(),
                    how='left', on=['feeder', 'objset', 'backfeed'])
    C.write_csv(S, 'p6_lhs_summary.csv'); print(G.to_string()); print(S.to_string())

if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
