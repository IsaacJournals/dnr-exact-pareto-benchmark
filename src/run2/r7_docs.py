"""Run 2, step 7: run_meta.json (label, versions, hardware, seeds, timings, output checksums),
determinism spot check (re-runs 4 benchmark runs and compares every non-timing field with the saved
rows) and GATES_RUN2.md / gates_run2.csv (PASS/FAIL, each computed from saved files)."""
import os, sys, json, platform, hashlib, glob, time, datetime
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C
import r3_bench

RES = C.OUT_RES
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def load_raw():
    R = pd.concat([pd.read_csv(RES + f'raw_{k}.csv', dtype={'found_bits': str}) for k in C.INSTANCES], ignore_index=True)
    R['variant'] = R.alg + '-' + R.enc
    return R

TIMING = ['cpu_s_full_run', 'wall_s_full_run']
def determinism_check(R):
    tasks = [('33-R0', 'PLS', 'tree', '-', 0), ('33-R0', 'NSGA2', 'E1R', None, 1), ('69-R0', 'RS', 'E2', '-', 2),
             ('33-R1', 'SPEA2', 'E2', None, 3)]
    ch = pd.read_csv(RES + 'tuning_choice.csv'); st = {(r.alg, r.enc): r.chosen_setting for r in ch.itertuples()}
    out = []
    for ik, a, e, s, seed in tasks:
        s = s or st[(a, e)]
        rows, _ = C.one_run((ik, a, e, s, seed))
        new = pd.DataFrame(rows).drop(columns=TIMING)
        old = R[(R.instance == ik) & (R.alg == a) & (R.enc == e) & (R.seed == seed)].drop(columns=TIMING + ['variant'])
        old = old.sort_values('budget').reset_index(drop=True); new = new.sort_values('budget').reset_index(drop=True)
        new = new[old.columns]
        eq = True
        for c in old.columns:
            x, y = old[c].to_numpy(), new[c].to_numpy()
            if x.dtype.kind in 'fc' or y.dtype.kind in 'fc':
                x = x.astype(float); y = y.astype(float)
                eq &= bool(np.all((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-12)))
            else:
                eq &= bool(np.all(x.astype(str) == y.astype(str)))
        out.append(dict(instance=ik, alg=a, enc=e, setting=s, seed=seed, identical_non_timing_fields=eq))
    D = pd.DataFrame(out); D.to_csv(RES + 'determinism_check.csv', index=False)
    return D

def gates(R, D):
    G = []
    gt = pd.read_csv(RES + 'checks_ground_truth.csv'); fr = pd.read_csv(RES + 'checks_fronts.csv')
    cnt = gt[gt.check.isin(['n_radial_enumerated', 'matrix_tree_count', 'n_candidate_subsets', 'cotree_set_equals_table', 'n_pf_nonconverged'])]
    G.append(('Counts reproduced (33-bus 50,751, 69-bus 407,924; matrix-tree; non-converged)', bool(cnt.ok.all()),
              'checks_ground_truth.csv rows ' + ', '.join(f'{r.feeder}:{r.check}={r.run2}' for r in cnt.itertuples() if r.check in ('n_radial_enumerated', 'matrix_tree_count'))))
    so = gt[gt.check.str.startswith('min_')]
    G.append(('Single-objective optima reproduced (power flow re-run on the argmin configurations)', bool(so.ok.all()),
              'checks_ground_truth.csv, ' + '; '.join(f'{r.feeder}:{r.check}={r.run2:.4f}' if isinstance(r.run2, float) else f'{r.feeder}:{r.check}' for r in so.itertuples())))
    G.append(('Exact fronts recomputed = run-1 fronts (all 7 instances)', bool(fr.identical_to_run1.all()), 'checks_fronts.csv identical_to_run1'))
    n = R.groupby(['instance', 'budget', 'variant']).seed.agg(['count', 'nunique', 'min', 'max'])
    ok = bool(((n['count'] == 30) & (n['nunique'] == 30) & (n['min'] == 0) & (n['max'] == 29)).all())
    G.append(('30 seeds (0-29) per cell', ok, f'{len(n)} cells (instance x budget x variant); seed counts {sorted(int(x) for x in n["count"].unique())}'))
    # equal unique budgets: all runs of an instance/budget share B and the raw cap; every run ended by B or by the raw cap
    bad = 0; notspent = 0
    for (ik, B), g in R.groupby(['instance', 'budget']):
        bs = C.BUDGETS[C.INSTANCES[ik]['feeder']]; cap = C.RAW_CAP_FACTOR * max(bs)
        bad += int(((g.n_unique_evals > B)).sum())
        stop_ok = (g.n_unique_total >= max(bs)) | (g.n_raw_total >= cap)
        bad += int((~stop_ok).sum()); notspent += int((~g.budget_spent).sum())
    G.append(('Equal unique-evaluation budgets (same B and same raw cap for every variant; no run exceeds B; every run ends at B or at the cap)',
              bad == 0, f'violations {bad}; runs that stagnated before spending B (forfeited budget, reported): {notspent} of {len(R)} run-budget rows (aggregate_run2.csv runs_budget_spent, runs_hit_raw_cap)'))
    oc = pd.read_csv(RES + 'operators_check_summary.csv'); tuned = oc[oc.config == 'tuned']
    G.append(('Same operators verified (operator types, probabilities, vtype, repair and population size identical across the six MOEAs per encoding; eta values from the equal tuning)',
              bool(tuned.identical_operator_types_and_probs.all()), 'operators_check_summary.csv (config = tuned): ' + '; '.join(f'{r.enc}: differing={r.differing}' for r in tuned.itertuples())))
    mc = ['hv_ratio', 'igd_plus', 'gd', 'frac_found', 'pop_hv_ratio', 'pop_igd_plus', 'pop_gd', 'pop_frac_found']
    X = R[mc].to_numpy(float); nn = int((~np.isfinite(X)).sum())
    G.append(('No NaN (or infinite) metrics', nn == 0, f'{nn} non-finite values in {len(mc)} metric columns x {len(R)} rows (evals_to_* are NaN by definition when not reached)'))
    fc = pd.read_csv(RES + 'figure_regeneration_check.csv')
    G.append(('Every figure regenerated from its CSV and diffed (PNG pixel-identical)', bool(fc.png_identical_after_regeneration.all() and fc.pdf_exists.all()),
              f'figure_regeneration_check.csv: {int(fc.png_identical_after_regeneration.sum())}/{len(fc)} identical'))
    need = ['stats_friedman_run2.csv', 'stats_ranks_run2.csv', 'pls_comparison.csv', 'aggregate_run2.csv', 'across_instance_ranks.csv',
            'across_instance_friedman.csv', 'encoding_effect.csv', 'accounting_sensitivity.csv', 'accounting_sensitivity_ranks.csv']
    miss = [f for f in need if not os.path.exists(RES + f)]
    G.append(('Stats files present', not miss, 'missing: ' + (', '.join(miss) if miss else 'none') + f'; checked {len(need)} files'))
    G.append(('Determinism spot check (4 runs re-executed, all non-timing fields identical)', bool(D.identical_non_timing_fields.all()), 'determinism_check.csv'))
    return G

if __name__ == '__main__':
    t0 = time.time(); R = load_raw()
    D = determinism_check(R)
    G = gates(R, D)
    pd.DataFrame(G, columns=['gate', 'pass', 'evidence']).to_csv(RES + 'gates_run2.csv', index=False)
    L = ['# Run-2 gates', '', f'Generated by `src/run2/r7_docs.py` from the saved files ({datetime.date.today().isoformat()}). Label: STANDARD_RUN.', '',
         '| # | gate | result | evidence |', '|---|---|---|---|']
    for i, (g, ok, ev) in enumerate(G, 1): L.append(f'| {i} | {g} | {"PASS" if ok else "FAIL"} | {ev} |')
    open(RES + 'GATES_RUN2.md', 'w').write('\n'.join(L) + '\n')
    import pymoo, scipy, matplotlib
    logs = {}
    for f in ['r2_tune.log', 'r3_bench.log']:
        p = C.OUT_LOG + f
        if os.path.exists(p):
            tl = [l for l in open(p) if l.startswith('total')]
            logs[f] = tl[-1].strip() if tl else None
    files = sorted(glob.glob(RES + '*.csv') + glob.glob(RES + '*.csv.gz') + glob.glob(RES + '*.json'))
    files = [f for f in files if not f.endswith('run_meta.json')]
    meta = dict(run_label='STANDARD_RUN', entry_point='src/run2/run_all.sh', protocol='results/run2/PROTOCOL.md',
                deterministic=('yes: all random streams are seeded (pymoo seed = run seed; repair rng 10000+seed; RS/PLS rng = seed; '
                               'mechanism sampling seed 2026); only the timing columns cpu_s_*/wall_s_* differ between executions; '
                               'see determinism_check.csv'),
                python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
                n_cpus=os.cpu_count(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                pymoo=pymoo.__version__, matplotlib=matplotlib.__version__,
                seeds=dict(benchmark=C.SEEDS, tuning=C.TUNE_SEEDS, mechanisms=2026, bootstrap=0),
                budgets_unique=C.BUDGETS, raw_cap_factor=C.RAW_CAP_FACTOR, population=C.POP,
                instances={k: dict(v) for k, v in C.INSTANCES.items()}, timing_log_totals_s=logs,
                n_benchmark_runs=int(len(R) // 2), generated=datetime.datetime.utcnow().isoformat() + 'Z',
                output_sha256={os.path.basename(f): sha(f) for f in files})
    json.dump(meta, open(RES + 'run_meta.json', 'w'), indent=1, default=str)
    print(pd.DataFrame(G, columns=['gate', 'pass', 'evidence']).to_string()); print('total', round(time.time() - t0, 1))
