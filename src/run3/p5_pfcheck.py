"""Run 3, P5: independent power-flow verification of the objective table.
(a) Own polar Newton-Raphson (full Jacobian, MATPOWER dSbus/dV formulas, flat start, constant-power loads,
    slack 1.0 p.u., tolerance max |power mismatch| < 1e-11 p.u. (1e-4 W on the 10 MVA base), <= 50 iterations).
    Validation: base case (all tie switches open) against the backward/forward sweep (BFS) value and the
    literature values of the MATPOWER cases (printed side by side; not assumed).
(b) Full mode: NR on EVERY radial configuration of both feeders (BFS-converged and BFS-non-converged).
    Loss/Vmin differences NR - BFS; all seven benchmark fronts (and the F2S/V90 variants) recomputed with NR
    loss and NR feasibility -> identical vectors and configurations? (gate G5).
(c) BFS-non-converged configurations: NR result at nominal load; for those NR does not solve, the largest load
    scaling lambda* in [0, 1] at which NR converges (continuation by bisection, warm start, 14 steps);
    every NR-solvable one is tested for membership of the exact fronts (would it have been wrongly excluded?);
    BFS re-run with 20,000 iterations.
(d) pandapower Newton-Raphson (pandapower 3.x, separate venv, tolerance 1e-10 MVA) on all front configurations,
    a random sample of converged configurations and a sample of non-converged ones.
(e) Rounding sensitivity: fronts with loss/ENS rounded to 1e-3, 1e-6 (run 2) and 1e-9 (SAIDI 1e-6/1e-9/1e-12).
(f) Minimum-voltage distribution in the U-feasible set.
SMOKE: (b) on front configurations + 200 random configurations per feeder; (c) on 100 non-converged; (d) on 20.
Usage: python p5_pfcheck.py nproc"""
import os, sys, json, subprocess, glob, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C
core = C.core
from pareto import round_obj, nondominated_unique

TOL = 1e-11; MAXIT = 50     # 1e-11 p.u. on 10 MVA = 1e-7 kW, below the 1e-6 kW rounding unit
VENV_PY = os.environ.get('RUN3_PP_PYTHON', '/opt/venv_pp/bin/python')
SETS = {'F2E': ['loss_kw', 'ENS_R0'], 'F2E_R1': ['loss_kw', 'ENS_R1'], 'F2E_R2': ['loss_kw', 'ENS_R2'],
        'F3': ['loss_kw', 'ENS_R0', 'SAIDI_R0'], 'F2S': ['loss_kw', 'SAIDI_R0']}

_G = {}
def feeder(name):
    if name not in _G:
        d = core.load_feeder(name); nodes = d['nodes']; idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes); f = np.array([idx[v] for v in d['fb']]); t = np.array([idx[v] for v in d['tb']])
        y = 1.0 / d['z']
        Y = np.zeros((n, n), complex)
        np.add.at(Y, (f, f), y); np.add.at(Y, (t, t), y); np.add.at(Y, (f, t), -y); np.add.at(Y, (t, f), -y)
        Sload = np.array([d['S'][v] for v in nodes])
        s0 = idx[d['S0']]; pq = np.array([i for i in range(n) if i != s0])
        _G[name] = dict(d=d, Y=Y, f=f, t=t, y=y, S=Sload, s0=s0, pq=pq, base=d['base'])
    return _G[name]

def nr(G, opens, lam=1.0, V0=None):
    Y = G['Y'].copy(); f, t, y = G['f'], G['t'], G['y']
    for k in opens:
        Y[f[k], f[k]] -= y[k]; Y[t[k], t[k]] -= y[k]; Y[f[k], t[k]] += y[k]; Y[t[k], f[k]] += y[k]
    pq = G['pq']; npq = len(pq); Sspec = -lam * G['S']
    V = np.ones(len(Y), complex) if V0 is None else V0.copy()
    for it in range(MAXIT + 1):
        I = Y @ V; Sc = V * np.conj(I); mis = (Sc - Sspec)[pq]
        F = np.concatenate([mis.real, mis.imag])
        if not np.all(np.isfinite(F)): return None, it
        if np.max(np.abs(F)) < TOL:
            return V, it
        if it == MAXIT: return None, it
        Vn = V / np.abs(V)                       # dSbus/dV (MATPOWER), diagonal products written as broadcasting
        dVm = V[:, None] * np.conj(Y * Vn[None, :]) + np.diag(np.conj(I) * Vn)
        dVa = 1j * V[:, None] * np.conj(np.diag(I) - Y * V[None, :])
        J = np.block([[dVa[np.ix_(pq, pq)].real, dVm[np.ix_(pq, pq)].real],
                      [dVa[np.ix_(pq, pq)].imag, dVm[np.ix_(pq, pq)].imag]])
        try:
            dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return None, it
        Va = np.angle(V); Vm = np.abs(V)
        Va[pq] += dx[:npq]; Vm[pq] += dx[npq:]
        if np.any(Vm[pq] <= 0.0): return None, it
        V = Vm * np.exp(1j * Va)
    return None, MAXIT

def loss_of(G, opens, V):
    Y = G['Y'].copy(); f, t, y = G['f'], G['t'], G['y']
    for k in opens:
        Y[f[k], f[k]] -= y[k]; Y[t[k], t[k]] -= y[k]; Y[f[k], t[k]] += y[k]; Y[t[k], f[k]] += y[k]
    return float((V * np.conj(Y @ V)).sum().real * G['base'] * 1000.0)

def work(args):
    name, cfgs, opens, do_lambda = args
    G = feeder(name); out = []
    for c, o in zip(cfgs, opens):
        V, it = nr(G, o)
        r = dict(feeder=name, cfg_id=int(c), nr_conv=V is not None, nr_iters=it)
        if V is not None:
            r.update(nr_loss_kw=loss_of(G, o, V), nr_vmin=float(np.abs(V).min()))
        elif do_lambda:          # continuation by bisection on the load scale, warm start from the last solved point
            lo, hi, Vlo = 0.0, 1.0, np.ones(len(G['Y']), complex)
            for _ in range(14):
                mid = 0.5 * (lo + hi); Vm_, _it = nr(G, o, lam=mid, V0=Vlo)
                if Vm_ is not None: lo, Vlo = mid, Vm_
                else: hi = mid
            r.update(lambda_star_lo=lo, lambda_star_hi=hi)
        out.append(r)
    return out

def run_pool(name, cfgs, opens, nproc, do_lambda=False, chunk=500):
    jobs = [(name, cfgs[i:i + chunk], opens[i:i + chunk], do_lambda) for i in range(0, len(cfgs), chunk)]
    with Pool(nproc) as p:
        res = p.map(work, jobs)
    return pd.DataFrame([r for part in res for r in part])

def fronts_from(df, cols, feas):
    sub = df[feas]
    F = np.column_stack([round_obj(c, sub[c].to_numpy()) for c in cols])
    U, inv, nd = nondominated_unique(F)
    return set(map(tuple, U[nd])), set(sub.cfg_id.to_numpy()[nd[inv]])

def bfs_more_iters(args):
    name, opens = args
    d = core.load_feeder(name); r = core.evaluate_batch(d, opens, rel_keys=(), maxit=20000)
    return r['conv'], r['loss_kw'], r['vmin']

TIM = []
def main(nproc):
    rows_val = []; allres = []
    pf_lit = {'33': 'case33bw: 202.67 kW is the loss usually quoted for the base case',
              '69': 'case69: about 224.9-225.0 kW is usually quoted for the base case'}
    for name in ('33', '69'):
        df = pd.read_parquet(C.RUN1 + f'configs_{name}.parquet'); G = feeder(name); d = G['d']; m = core.cyclomatic(d)
        oc = [f'open{j+1}' for j in range(m)]; opens_all = df[oc].to_numpy().astype(int) - 1
        base = np.sort(np.where(d['st'] == 0)[0]); bm = np.where(np.all(np.sort(opens_all, 1) == base, 1))[0][0]
        V, it = nr(G, base)
        rows_val.append(dict(feeder=name, base_open=(base + 1).tolist(), nr_iters=it, nr_base_loss_kw=loss_of(G, base, V),
                             bfs_base_loss_kw=float(df.loss_kw.iloc[bm]), nr_base_vmin=float(np.abs(V).min()),
                             bfs_base_vmin=float(df.vmin.iloc[bm]), literature_note=pf_lit[name]))
        front_ids = set()
        for f_ in glob.glob(C.RUN1 + f'front_{name}_*.csv'):
            front_ids |= set(pd.read_csv(f_).cfg_id.astype(int))
        rng = np.random.default_rng(5)
        if C.SMOKE:
            sel = np.array(sorted(front_ids | set(rng.choice(len(df), 200, replace=False).tolist())))
        else:
            sel = np.arange(len(df))
        t0 = time.time(); R = run_pool(name, df.cfg_id.to_numpy()[sel], opens_all[sel], nproc); TIM.append(dict(feeder=name, step='nr_all', n=len(sel), wall_s=time.time() - t0, n_total_full=len(df)))
        R = R.merge(df[['cfg_id', 'loss_kw', 'vmin', 'conv']], on='cfg_id')
        R['in_any_front'] = R.cfg_id.isin(front_ids)
        allres.append(R)
        # (c) BFS-non-converged
        nc = df[~df.conv]
        ncs = nc.iloc[rng.choice(len(nc), 100, replace=False)] if C.SMOKE else nc
        t0 = time.time(); RL = run_pool(name, ncs.cfg_id.to_numpy(), ncs[oc].to_numpy().astype(int) - 1, nproc, do_lambda=True, chunk=100)
        TIM.append(dict(feeder=name, step='nr_nonconv_lambda', n=len(ncs), wall_s=time.time() - t0, n_total_full=len(nc)))
        RL.to_csv(C.RES + f'p5_nonconverged_nr_{name}.csv', index=False)
        o = ncs[oc].to_numpy().astype(int) - 1
        jobs = [(name, o[i:i + 250]) for i in range(0, len(o), 250)]
        t0 = time.time()
        with Pool(nproc) as p: br = p.map(bfs_more_iters, jobs)
        TIM.append(dict(feeder=name, step='bfs20000_nonconv', n=len(ncs), wall_s=time.time() - t0, n_total_full=len(nc)))
        bconv = np.concatenate([b[0] for b in br])
        pd.DataFrame(dict(cfg_id=ncs.cfg_id.to_numpy(), bfs20000_conv=bconv, bfs20000_loss_kw=np.concatenate([b[1] for b in br]),
                          bfs20000_vmin=np.concatenate([b[2] for b in br]))).to_csv(C.RES + f'p5_nonconverged_bfs20000_{name}.csv', index=False)
        # would any NR-solvable non-converged configuration enter a benchmark front?
        sol = RL[RL.nr_conv].merge(df, on='cfg_id')
        wrong = []
        for sk, cols in SETS.items():
            fr = pd.read_csv(C.RUN1 + f'front_{name}_{sk}_U.csv'); P = fr[[c + '_r' for c in cols]].to_numpy(float)
            for r in sol.itertuples():
                f = np.array([round_obj('loss_kw', r.nr_loss_kw)] + [round_obj(c, getattr(r, c)) for c in cols[1:]])
                dominated = np.any(np.all(P <= f, 1) & np.any(P < f, 1))
                if not dominated: wrong.append(dict(feeder=name, objset=sk, cfg_id=r.cfg_id, nr_loss_kw=r.nr_loss_kw, nr_vmin=r.nr_vmin))
        pd.DataFrame(wrong, columns=['feeder', 'objset', 'cfg_id', 'nr_loss_kw', 'nr_vmin']).to_csv(C.RES + f'p5_wrongly_excluded_{name}.csv', index=False)
        rows_val[-1].update(n_bfs_nonconverged=len(nc), n_checked=len(ncs), n_nr_converged=int(RL.nr_conv.sum()),
                            n_bfs20000_converged=int(bconv.sum()),
                            n_nr_solvable_entering_a_front=len(wrong),
                            lambda_star_hi_max=float(RL.lambda_star_hi.max()) if 'lambda_star_hi' in RL else np.nan,
                            n_lambda_star_hi_eq_1=int((RL.get('lambda_star_hi', pd.Series(dtype=float)) >= 1.0).sum()))
        # (e) rounding sensitivity and (f) vmin distribution (from the run-1 table)
        rs = []
        for sk, cols in SETS.items():
            fr0 = pd.read_csv(C.RUN1 + f'front_{name}_{sk}_U.csv')
            for dec in (3, 6, 9):
                sub = df[df.conv]; dd = {c: (dec if not c.startswith('SAIDI') else dec + 3) for c in cols}
                F = np.column_stack([np.round(sub[c].to_numpy(), dd[c]) for c in cols])
                U, inv, nd = nondominated_unique(F); ids = set(sub.cfg_id.to_numpy()[nd[inv]])
                rs.append(dict(feeder=name, objset=sk, decimals_loss_ens=dec, n_vectors=int(nd.sum()), n_configs=len(ids),
                               same_configs_as_run2=ids == set(fr0.cfg_id), n_vectors_run2=fr0.vec_id.nunique(), n_configs_run2=len(fr0)))
        pd.DataFrame(rs).to_csv(C.RES + f'p5_rounding_{name}.csv', index=False)
        v = df.loc[df.conv, 'vmin']
        rows_val[-1].update(vmin_q=json.dumps(dict(zip(['min', 'q01', 'q10', 'q50', 'q90', 'max'], np.quantile(v, [0, .01, .1, .5, .9, 1]).round(4).tolist()))),
                            share_vmin_below_090=float((v < 0.90).mean()), share_vmin_below_080=float((v < 0.80).mean()),
                            share_vmin_below_050=float((v < 0.50).mean()))
    R = pd.concat(allres, ignore_index=True)
    R['dloss_kw'] = R.nr_loss_kw - R.loss_kw; R['dvmin'] = R.nr_vmin - R.vmin
    R.drop(columns=[c for c in R.columns if c == 'nr_V'], errors='ignore').to_csv(C.RES + 'p5_nr_vs_bfs.csv', index=False)
    both = R[R.conv & R.nr_conv]
    summ = R.groupby('feeder').apply(lambda g: pd.Series(dict(
        n_checked=len(g), n_bfs_conv=int(g.conv.sum()), n_nr_conv=int(g.nr_conv.sum()),
        n_bfs_conv_nr_not=int((g.conv & ~g.nr_conv).sum()), n_nr_conv_bfs_not=int((~g.conv & g.nr_conv).sum()),
        max_abs_dloss_kw=float(g.loc[g.conv & g.nr_conv, 'dloss_kw'].abs().max()),
        max_rel_dloss=float((g.loc[g.conv & g.nr_conv, 'dloss_kw'].abs() / g.loc[g.conv & g.nr_conv, 'loss_kw']).max()),
        max_abs_dvmin=float(g.loc[g.conv & g.nr_conv, 'dvmin'].abs().max()),
        front_configs_checked=int(g.in_any_front.sum()),
        front_max_abs_dloss_kw=float(g.loc[g.in_any_front, 'dloss_kw'].abs().max()))), include_groups=False).reset_index()
    summ.to_csv(C.RES + 'p5_nr_summary.csv', index=False)
    pd.DataFrame(rows_val).to_csv(C.RES + 'p5_validation.csv', index=False)
    # gate G5 (full mode only): fronts recomputed with NR loss and NR feasibility identical to run 2
    g5 = []
    if not C.SMOKE:
        for name in ('33', '69'):
            df = pd.read_parquet(C.RUN1 + f'configs_{name}.parquet').merge(
                R[R.feeder == name][['cfg_id', 'nr_conv', 'nr_loss_kw']], on='cfg_id')
            dn = df.copy(); dn['loss_kw'] = dn.nr_loss_kw
            for sk, cols in SETS.items():
                v0, c0 = fronts_from(df, cols, df.conv.to_numpy()); v1, c1 = fronts_from(dn, cols, dn.nr_conv.to_numpy())
                g5.append(dict(feeder=name, objset=sk, identical_vectors=v0 == v1, identical_configs=c0 == c1,
                               n_vectors_bfs=len(v0), n_vectors_nr=len(v1)))
    pd.DataFrame(g5).to_csv(C.RES + 'gate_G5_fronts_nr.csv', index=False)
    # (d) pandapower
    pp_rows = []
    for name in ('33', '69'):
        G = feeder(name); d = G['d']; df = pd.read_parquet(C.RUN1 + f'configs_{name}.parquet'); m = core.cyclomatic(d)
        oc = [f'open{j+1}' for j in range(m)]
        front_ids = sorted(set().union(*[set(pd.read_csv(f_).cfg_id.astype(int)) for f_ in glob.glob(C.RUN1 + f'front_{name}_*_U.csv')]))
        rng = np.random.default_rng(7)
        conv_s = rng.choice(df.cfg_id[df.conv].to_numpy(), 10 if C.SMOKE else 300, replace=False)
        nc_s = rng.choice(df.cfg_id[~df.conv].to_numpy(), 10 if C.SMOKE else 300, replace=False)
        ids = (front_ids[:10] if C.SMOKE else front_ids) + list(conv_s) + list(nc_s)
        Zb = float(d['r'][0] / d['rpu'][0])                      # ohm base used by the loader (Vbase^2 / Sbase)
        net = dict(feeder=name, vn_kv=float(np.sqrt(Zb * d['base'] * 1e6) / 1e3), base_mva=float(d['base']), nodes=[int(v) for v in d['nodes']],
                   slack=int(d['S0']), p_mw=[float(d['S'][v].real * d['base']) for v in d['nodes']],
                   q_mvar=[float(d['S'][v].imag * d['base']) for v in d['nodes']],
                   fb=[int(v) for v in d['fb']], tb=[int(v) for v in d['tb']],
                   r_ohm=[float((d['z'][k] * Zb).real) for k in range(d['L'])],
                   x_ohm=[float((d['z'][k] * Zb).imag) for k in range(d['L'])],
                   cfgs=[int(c) for c in ids], opens=[(df.loc[df.cfg_id == c, oc].to_numpy()[0] - 1).astype(int).tolist() for c in ids])
        jf = C.CACHE + f'p5_pp_in_{name}.json'; of = C.CACHE + f'p5_pp_out_{name}.csv'
        json.dump(net, open(jf, 'w'))
        if os.path.exists(VENV_PY):
            subprocess.run([VENV_PY, '-I', os.path.join(C.HERE, 'p5_pandapower_worker.py'), jf, of], check=True)
            P = pd.read_csv(of).merge(df[['cfg_id', 'loss_kw', 'vmin', 'conv']], on='cfg_id')
            P['front'] = P.cfg_id.isin(front_ids); P['feeder'] = name; pp_rows.append(P)
        else:
            print('pandapower venv not found at', VENV_PY, '- (d) skipped', flush=True)
    if pp_rows:
        P = pd.concat(pp_rows); P['dloss_kw'] = P.pp_loss_kw - P.loss_kw
        P.to_csv(C.RES + 'p5_pandapower_vs_bfs.csv', index=False)
        print(P.groupby(['feeder', 'conv']).agg(n=('cfg_id', 'count'), pp_conv=('pp_conv', 'sum'),
                                               max_abs_dloss=('dloss_kw', lambda x: x.abs().max())).to_string())
    pd.DataFrame(TIM).to_csv(C.RES + 'p5_timing.csv', index=False)
    print(pd.DataFrame(rows_val).T.to_string()); print(summ.to_string())

if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
