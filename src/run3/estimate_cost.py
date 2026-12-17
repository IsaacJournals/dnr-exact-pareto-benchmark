"""Run 3: CPU-hour and wall-time estimate of the FULL run, from measured costs.
Optimisation parts: every full-mode task gets the mean run-2 CPU seconds of the same (instance, algorithm,
base encoding) at cap x5 (results/run2/raw_*.csv), times a multiplier:
  P1 rerun 1.0 (+ logging overhead measured in the smoke run);
  P2 E2N, E2M 1.0; E2D, E2DN, E1RD: measured smoke ratio of CPU per raw look-up vs E2 / E1R (upper bound: the
     run is assumed to use the whole x5 cap);
  P3 x20: 1 + 3 * share of the cell's run-2 runs that hit the x5 cap (upper bound 4 for capped runs);
     none: central = 1 + (k - 1) * cap share with k = 1.5 (E1R), 2.5 (E1P), 10 (E2 and MOEA/D, i.e. the 50x
     safety ceiling); upper = 10 for every capped run;
  P4 tuning/test/ablation: run-2 cost of the same cell (population 100 does not change the look-up cap).
Look-up parts (P5, P6, P7): smoke wall time scaled by the number of configurations / draws (p5_timing.csv,
p6_timing.csv). Wall time = CPU / (4 x 0.95). Output: estimate_full_run.csv (in the smoke results folder)."""
import os, sys, glob
import numpy as np, pandas as pd
os.environ.setdefault('RUN3_SMOKE', '1')
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C
C2 = C.C2

def run2_costs():
    R = pd.concat([pd.read_csv(f) for f in glob.glob(C.RUN2 + 'raw_*.csv')], ignore_index=True)
    R = R[R.budget_level == 'large']
    return R.groupby(['instance', 'alg', 'enc']).agg(cpu=('cpu_s_full_run', 'mean'), cap=('hit_raw_cap', 'mean')).to_dict('index')

def smoke_ratios():
    rat = {}
    f = C.RES + 'p2_raw.csv'; g = C.RES + 'p1_raw.csv'
    if os.path.exists(f) and os.path.exists(g):
        D = pd.concat([pd.read_csv(f), pd.read_csv(g)]); D = D[D.budget_level == 'large']
        D['cpr'] = D.cpu_s_full_run / D.n_raw_total.clip(lower=1)
        m = D.groupby(['instance', 'alg', 'enc']).cpr.mean()
        for e, b in (('E2D', 'E2'), ('E2DN', 'E2'), ('E1RD', 'E1R'), ('E2N', 'E2'), ('E2M', 'E2')):
            r = [m[(i, a, e)] / m[(i, a, b)] for (i, a, ee) in m.index if ee == e and (i, a, b) in m.index]
            rat[e] = float(np.median(r)) if r else 1.0
    return rat

def smoke_cpu_per_unique():
    f = C.RES + 'p2_raw.csv'
    if not os.path.exists(f): return {}
    D = pd.read_csv(f); D = D[D.budget_level == 'large']
    D['cpu_u'] = D.cpu_s_full_run / D.n_unique_total.clip(lower=1)
    return {(str(fd), a, e): v for (fd, a, e), v in D.groupby(['feeder', 'alg', 'enc']).cpu_u.mean().items()}

def p5_calibration():
    """micro-timing of the P5 steps on a few configurations (single process CPU seconds per configuration)."""
    import time
    import p5_pfcheck as P5
    out = {}
    for name in ('33', '69'):
        df = pd.read_parquet(C.RUN1 + f'configs_{name}.parquet'); o = df[[f'open{j+1}' for j in range(5)]].to_numpy().astype(int) - 1
        rng = np.random.default_rng(0); i1 = rng.choice(np.where(df.conv)[0], 100, replace=False); i2 = rng.choice(np.where(~df.conv)[0], 10, replace=False)
        t = time.process_time(); P5.work((name, df.cfg_id.values[i1], o[i1], False)); a = (time.process_time() - t) / 100
        t = time.process_time(); P5.work((name, df.cfg_id.values[i2], o[i2], True)); b = (time.process_time() - t) / 10
        t = time.process_time(); P5.bfs_more_iters((name, o[i2])); cc = (time.process_time() - t) / 10
        out[name] = a * len(df) + (b + cc) * int((~df.conv).sum())
    return sum(out.values()) * 1.2      # + pandapower subset, rounding, fronts

def main():
    cost = run2_costs(); rat = smoke_ratios()
    full = dict(SEEDS=list(range(30)), TUNE=list(range(100, 110)))
    st2 = C.run2_settings()
    def c(ik, a, e):
        be = C.base_enc(e) if a in C.MOEAS else e
        if a == 'PLS': be = 'tree'
        return cost[(ik, a, be)]
    rows = []
    # P1
    n = 0; s = 0.0
    for ik in C.ALL7:
        encs = ['E1R', 'E1P', 'E2'] if C.INSTANCES[ik]['primary'] else ['E1R', 'E2']
        V = [(a, e) for a in C.MOEAS for e in encs] + [('RS', e) for e in encs] + [('PLS', 'tree')]
        for a, e in V: s += 30 * c(ik, a, e)['cpu']; n += 30
    rows.append(dict(part='P1 benchmark re-run with logs', runs=n, cpu_h=s / 3600, cpu_h_upper=s / 3600 * 1.1))
    # P2: dup-filter variants spend their unique budget with few raw look-ups but each look-up is dearer.
    # central = smoke CPU per unique evaluation (same alg, else NSGA2 scaled by the run-2 E2 cost ratio of the alg)
    #           x large budget x 2 (duplicate rate grows with the archive), capped by the upper bound;
    # upper   = smoke CPU-per-look-up ratio x run-2 E2 cost (the run uses the whole x5 cap).
    cpu_u = smoke_cpu_per_unique()
    n = 0; s = 0.0; su = 0.0
    scope = C.BI6
    def p2cost(ik, a, e, base):
        x = c(ik, a, base)['cpu']; up = x * rat.get(e, 1.0)
        if e in ('E2N', 'E2M'): return x, x
        fd = C.INSTANCES[ik]['feeder']; Bl = C2.BUDGETS[fd][1]
        k = (fd, a, e) if (fd, a, e) in cpu_u else (fd, 'NSGA2', e)
        if k not in cpu_u: return up, up
        scale = 1.0 if k[1] == a else c(ik, a, base)['cpu'] / c(ik, 'NSGA2', base)['cpu']
        return min(up, cpu_u[k] * Bl * 2 * scale), up
    s_np = 0.0; su_np = 0.0; n_np = 0
    for ik in scope:
        for a in C.MOEAS:
            m, u = p2cost(ik, a, 'E2D', 'E2'); s += 30 * m; su += 30 * u; n += 30
            if ik not in ('33-R0', '69-R0'): s_np += 30 * m; su_np += 30 * u; n_np += 30
    for ik in ['33-R0', '69-R0']:
        for a in C.MOEAS:
            for e in ('E2N', 'E2DN', 'E2M'):
                m, u = p2cost(ik, a, e, 'E2'); s += 30 * m; su += 30 * u; n += 30
            m, u = p2cost(ik, a, 'E1RD', 'E1R'); s += 30 * m; su += 30 * u; n += 30
    rows.append(dict(part='P2 encoding interventions, primary instances', runs=n - n_np, cpu_h=(s - s_np) / 3600, cpu_h_upper=(su - su_np) / 3600))
    rows.append(dict(part='P2 E2D on the 4 non-primary instances (tier B)', runs=n_np, cpu_h=s_np / 3600, cpu_h_upper=su_np / 3600))
    # P3
    for cap in ('x20', 'none'):
        n = 0; s = 0.0; su = 0.0
        for ik in ['69-R0', '69-R0-F3']:
            encs = ['E1R', 'E1P', 'E2'] if C.INSTANCES[ik]['primary'] else ['E1R', 'E2']
            for a in C.MOEAS:
                for e in encs:
                    x = c(ik, a, e)
                    if cap == 'x20': m = 1 + 3 * x['cap']; mu = 1 + 3 * x['cap']
                    else:
                        k = 10 if (e == 'E2' or a == 'MOEAD') else (2.5 if e == 'E1P' else 1.5)
                        m = 1 + (k - 1) * x['cap']; mu = 1 + 9 * x['cap']
                    s += 30 * x['cpu'] * m; su += 30 * x['cpu'] * mu; n += 30
        rows.append(dict(part=f'P3 cap {cap}', runs=n, cpu_h=s / 3600, cpu_h_upper=su / 3600))
    # P4
    n = 0; s = 0.0
    for ti in ('33-R1', '69-R1'):
        for a in C.MOEAS:
            for e in ('E1R', 'E2'): s += 8 * 10 * c(ti, a, e)['cpu']; n += 80
    rows.append(dict(part='P4 held-out tuning (8 settings x 10 seeds)', runs=n, cpu_h=s / 3600, cpu_h_upper=s / 3600 * 1.3))
    n = 0; s = 0.0
    for ik in C.ALL7:
        for a in C.MOEAS:
            for e in ('E1R', 'E2'): s += 30 * c(ik, a, e)['cpu']; n += 30
    rows.append(dict(part='P4T test re-run', runs=n, cpu_h=s / 3600, cpu_h_upper=s / 3600 * 1.3))
    n = 0; s = 0.0
    for ik in ['33-R0', '69-R0']:
        for a in C.MOEAS:
            for e in ('E1R', 'E1P', 'E2'):
                k = 3 - 1
                s += k * 30 * c(ik, a, e)['cpu']; n += k * 30
    rows.append(dict(part='P4B tuning x accounting ablation', runs=n, cpu_h=s / 3600, cpu_h_upper=s / 3600 * 1.2))
    # look-up parts
    w5 = p5_calibration(); rows.append(dict(part='P5 power-flow verification (calibrated)', runs=np.nan, cpu_h=w5 / 3600, cpu_h_upper=w5 / 3600 * 1.5))
    for f, label in (('p6_timing.csv', 'P6 reliability LHS'),):
        if os.path.exists(C.RES + f):
            T = pd.read_csv(C.RES + f)
            if label.startswith('P5'):
                w = float((T.wall_s / T.n * T.n_total_full).sum())
            else:
                pre = T[T.step == 'precompute_or_load'].wall_s.sum(); draws = T[T.step == 'lhs_draws']
                w = float(pre + (draws.wall_s / draws.n * 200 * 1.3).sum())   # + OAT and named sets
            rows.append(dict(part=label, runs=np.nan, cpu_h=w * 4 / 3600, cpu_h_upper=w * 4 / 3600 * 1.5))
    rows.append(dict(part='P1/P8 analyses, P7 counts', runs=np.nan, cpu_h=1.0, cpu_h_upper=3.0))
    E = pd.DataFrame(rows)
    # tier A = every item of the run-3 brief; tier B = additions (E2D on the 4 non-primary instances, P4B ablation)
    E['tier'] = ['B' if (('tier B' in p) or p.startswith('P4B')) else 'A' for p in E.part]
    for t in ('A', 'B'):
        sub = E[E.tier == t]
        E = pd.concat([E, pd.DataFrame([dict(part=f'TOTAL tier {t}', tier=t, runs=sub.runs.sum(), cpu_h=sub.cpu_h.sum(), cpu_h_upper=sub.cpu_h_upper.sum())])], ignore_index=True)
    E0 = E[~E.part.str.startswith('TOTAL')]
    tot = dict(part='TOTAL (A+B)', tier='A+B', runs=E0.runs.sum(), cpu_h=E0.cpu_h.sum(), cpu_h_upper=E0.cpu_h_upper.sum())
    E = pd.concat([E, pd.DataFrame([tot])], ignore_index=True)
    E['wall_h_4cores'] = E.cpu_h / (4 * 0.95); E['wall_h_4cores_upper'] = E.cpu_h_upper / (4 * 0.95)
    E.to_csv(C.RES + 'estimate_full_run.csv', index=False)
    pd.DataFrame([rat]).to_csv(C.RES + 'estimate_smoke_cost_ratios.csv', index=False)
    print(E.round(2).to_string()); print('smoke CPU-per-look-up ratios', rat)

if __name__ == '__main__':
    main()
