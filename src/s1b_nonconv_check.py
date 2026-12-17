"""Diagnose power-flow non-convergence: for a random sample of non-converged radial
configurations, find by bisection the largest uniform load scaling factor at which the
batched BFS converges (maxit 2000). A max scale < 1 indicates the configuration has no
power-flow solution at nominal load (beyond the voltage-collapse nose point).
Also re-runs the nominal case with maxit=5000."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

def main(name, nsamp=200):
    d = core.load_feeder(name); df = pd.read_parquet(os.path.join(RES, f'configs_{name}.parquet'))
    m = core.cyclomatic(d); oc = [f'open{j+1}' for j in range(m)]
    nc = df[~df.conv]
    rng = np.random.default_rng(1)
    samp = nc.iloc[rng.choice(len(nc), min(nsamp, len(nc)), replace=False)]
    opens = samp[oc].to_numpy().astype(int) - 1
    r = core.evaluate_batch(d, opens, rel_keys=(), maxit=5000)
    conv5000 = int(r['conv'].sum())
    S0 = d['S'].copy(); lo = np.zeros(len(opens)); hi = np.ones(len(opens))
    for _ in range(12):
        mid = (lo + hi) / 2
        res = np.zeros(len(opens), bool)
        for i in range(len(opens)):
            d['S'] = S0 * mid[i]
            res[i] = core.evaluate_batch(d, opens[i:i+1], rel_keys=(), maxit=2000)['conv'][0]
        lo = np.where(res, mid, lo); hi = np.where(res, hi, mid)
    d['S'] = S0
    out = dict(feeder=name, n_nonconverged=int(len(nc)), n_sampled=int(len(opens)),
               n_converged_with_maxit5000=conv5000,
               max_converging_load_scale_quantiles=dict(zip(['min', 'q25', 'median', 'q75', 'max'],
                    np.quantile(lo, [0, .25, .5, .75, 1]).round(4).tolist())),
               frac_sample_scale_below_1=float((hi < 1).mean()))
    print(json.dumps(out), flush=True)
    return out

if __name__ == '__main__':
    json.dump([main('33'), main('69')], open(os.path.join(RES, 'pf_nonconvergence_check.json'), 'w'), indent=1)
