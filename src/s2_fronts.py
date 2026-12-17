"""Step 3: exact Pareto fronts for all objective sets, unconstrained and Vmin>=0.90 p.u.
Outputs results/front_{feeder}_{set}_{cons}.csv (one row per Pareto-optimal configuration)
and results/fronts_summary.csv."""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pareto import round_obj, nondominated_unique
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

SETS = {
    'F2E': ['loss_kw', 'ENS_R0'], 'F2S': ['loss_kw', 'SAIDI_R0'], 'F3': ['loss_kw', 'ENS_R0', 'SAIDI_R0'],
    'F2E_R1': ['loss_kw', 'ENS_R1'], 'F2S_R1': ['loss_kw', 'SAIDI_R1'], 'F3_R1': ['loss_kw', 'ENS_R1', 'SAIDI_R1'],
    'F2E_R2': ['loss_kw', 'ENS_R2'], 'F2S_R2': ['loss_kw', 'SAIDI_R2'], 'F3_R2': ['loss_kw', 'ENS_R2', 'SAIDI_R2'],
}
CONS = {'U': None, 'V90': 0.90}

def front(df, cols, vlim):
    feas = df['conv'].to_numpy().copy()
    if vlim is not None: feas &= (df['vmin'].to_numpy() >= vlim)
    sub = df[feas]
    F = np.column_stack([round_obj(c, sub[c].to_numpy()) for c in cols])
    t = time.time(); U, inv, nd = nondominated_unique(F); tf = time.time() - t
    sel = nd[inv]
    fr = sub[sel].copy(); fr['vec_id'] = pd.factorize(inv[sel], sort=True)[0]
    for c in cols: fr[c + '_r'] = round_obj(c, fr[c].to_numpy())
    fr = fr.sort_values(cols + ['cfg_id'])
    Ufront = U[nd]
    return fr, Ufront, int(feas.sum()), tf

def main():
    rows = []
    for name in ['33', '69']:
        df = pd.read_parquet(os.path.join(RES, f'configs_{name}.parquet'))
        for sk, cols in SETS.items():
            for ck, vlim in CONS.items():
                fr, Uf, nfeas, tf = front(df, cols, vlim)
                fr.to_csv(os.path.join(RES, f'front_{name}_{sk}_{ck}.csv'), index=False)
                ideal = Uf.min(0); nadir = Uf.max(0)
                row = dict(feeder=name, objset=sk, objectives='|'.join(cols), constraint=ck, n_feasible=nfeas,
                           front_configs=len(fr), front_unique_vectors=len(Uf),
                           tied_configs=len(fr) - len(Uf), t_front_s=round(tf, 4))
                for j, c in enumerate(cols):
                    row[f'ideal_{j+1}'] = ideal[j]; row[f'nadir_{j+1}'] = nadir[j]
                rows.append(row); print(row, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'fronts_summary.csv'), index=False)

if __name__ == '__main__':
    main()
