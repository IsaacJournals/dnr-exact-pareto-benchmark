"""Run 2, step 1: re-verify ground truth (gates 'counts reproduced' and 'single-objective optima
reproduced') and the exact fronts used by run 2.
 * re-enumerates the radial configurations (GF(2) cotree test) and recomputes the matrix-tree count;
 * re-runs the batched power flow / reliability model on the minimum-loss configurations and on the
   per-objective minima, compares with the run-1 table (configs_*.parquet) and enumeration_summary.json;
 * recomputes every run-2 front from the table and compares it with the run-1 front files.
Writes results/run2/checks_ground_truth.csv and checks_fronts.csv."""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C
import core
from pareto import round_obj, nondominated_unique

rows = []
summ = {d['feeder']: d for d in json.load(open(os.path.join(C.IN_RES, 'enumeration_summary.json')))}
for fd_name in ['33', '69']:
    fd = C.get_feeder(fd_name); d = fd.d
    t0 = time.time(); cot, ncand = core.enumerate_cotrees(d); t_en = time.time() - t0
    mt = core.spanning_tree_count(d['fb'], d['tb'], d['nodes'])
    S = summ[fd_name]
    rows.append(dict(feeder=fd_name, check='n_radial_enumerated', run1=S['n_radial'], run2=len(cot), ok=len(cot) == S['n_radial']))
    rows.append(dict(feeder=fd_name, check='matrix_tree_count', run1=S['matrix_tree_count'], run2=int(mt), ok=int(mt) == S['matrix_tree_count']))
    rows.append(dict(feeder=fd_name, check='n_candidate_subsets', run1=S['n_candidate_subsets'], run2=int(ncand), ok=int(ncand) == S['n_candidate_subsets']))
    same_sets = set(map(tuple, np.sort(cot, 1).tolist())) == set(map(tuple, np.sort(fd.opens, 1).tolist()))
    rows.append(dict(feeder=fd_name, check='cotree_set_equals_table', run1=True, run2=bool(same_sets), ok=bool(same_sets)))
    rows.append(dict(feeder=fd_name, check='n_pf_nonconverged', run1=S['n_pf_nonconverged'], run2=int((~fd.feas).sum()), ok=int((~fd.feas).sum()) == S['n_pf_nonconverged']))
    # single-objective optima: recompute with the power flow for the argmin of every objective
    df = fd.df
    for obj in ['loss_kw', 'ENS_R0', 'ENS_R1', 'ENS_R2', 'SAIDI_R0']:
        v = round_obj(obj, df[obj].to_numpy()); v[~fd.feas] = np.inf
        idx = np.where(v == v.min())[0]
        out = core.evaluate_batch(d, fd.opens[idx])
        rec = round_obj(obj, out[obj])
        ok = bool(np.all(out['conv']) and np.all(rec == v[idx]))
        rows.append(dict(feeder=fd_name, check=f'min_{obj}', run1=float(v.min()), run2=float(rec.min()), ok=ok,
                         detail=f'{len(idx)} optimal configuration(s); open (1-based) ' + '; '.join(str((fd.opens[i] + 1).tolist()) for i in idx[:6])))
    ml = [sorted(o) for o in S['min_loss_ties_open']]
    mine = [sorted((fd.opens[i] + 1).tolist()) for i in np.where(round_obj('loss_kw', df.loss_kw.to_numpy()) == round_obj('loss_kw', np.array([np.nanmin(df.loss_kw)]))[0])[0]]
    rows.append(dict(feeder=fd_name, check='min_loss_open_sets', run1=str(ml), run2=str(sorted(mine)), ok=sorted(ml) == sorted(mine)))
    print(fd_name, 'enumeration', round(t_en, 2), 's', flush=True)
pd.DataFrame(rows).to_csv(C.OUT_RES + 'checks_ground_truth.csv', index=False)

fr = []
for key, spec in C.INSTANCES.items():
    I = C.get_inst(key); F = I.F.copy(); ok_rows = np.where(I.fd.feas)[0]
    U, inv, nd = nondominated_unique(F[ok_rows])
    cfgs = np.sort(ok_rows[nd[inv]])
    same = np.array_equal(cfgs, np.sort(I.front_cfgs))
    fr.append(dict(instance=key, objectives='|'.join(spec['objs']), front_file=spec['front'], n_front_configs=len(cfgs),
                   n_front_vectors=int(nd.sum()), n_front_configs_run1=len(I.front_cfgs), n_front_vectors_run1=len(I.PF),
                   identical_to_run1=bool(same), hv_exact_normalised=I.hv_exact,
                   ideal='|'.join(f'{x:.6f}' for x in I.ideal), nadir='|'.join(f'{x:.6f}' for x in I.nadir)))
pd.DataFrame(fr).to_csv(C.OUT_RES + 'checks_fronts.csv', index=False)
print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(fr).to_string())
