"""Run 3, P5(d): pandapower Newton-Raphson on given radial configurations (runs in a separate venv with
pandapower, called by p5_pfcheck.py with python -I). Input JSON: feeder data (bus loads in MW/Mvar, branch r/x in
ohm, slack) and the open-branch sets; output CSV: cfg_id, pp_conv, pp_loss_kw, pp_vmin, pp_iterations.
Settings: algorithm 'nr', init 'flat', tolerance_mva 1e-10, max_iteration 50, line charging 0."""
import sys, json, warnings
import numpy as np, pandas as pd
import pandapower as pp
warnings.filterwarnings('ignore')

def build(D):
    net = pp.create_empty_network(sn_mva=D['base_mva'])
    bix = {v: pp.create_bus(net, vn_kv=D['vn_kv']) for v in D['nodes']}
    pp.create_ext_grid(net, bix[D['slack']], vm_pu=1.0, va_degree=0.0)
    for v, p, q in zip(D['nodes'], D['p_mw'], D['q_mvar']):
        if p != 0 or q != 0: pp.create_load(net, bix[v], p_mw=p, q_mvar=q)
    lines = [pp.create_line_from_parameters(net, bix[a], bix[b], length_km=1.0, r_ohm_per_km=r, x_ohm_per_km=x,
                                            c_nf_per_km=0.0, max_i_ka=1e3) for a, b, r, x in zip(D['fb'], D['tb'], D['r_ohm'], D['x_ohm'])]
    return net, lines

if __name__ == '__main__':
    D = json.load(open(sys.argv[1])); net, lines = build(D); out = []
    for c, o in zip(D['cfgs'], D['opens']):
        net.line['in_service'] = True; net.line.loc[[lines[k] for k in o], 'in_service'] = False
        try:
            pp.runpp(net, algorithm='nr', init='flat', tolerance_mva=1e-10, max_iteration=50, calculate_voltage_angles=True)
            out.append(dict(cfg_id=c, pp_conv=True, pp_loss_kw=float(net.res_line.pl_mw.sum() * 1000.0),
                            pp_vmin=float(net.res_bus.vm_pu.min()), pp_iterations=int(net._ppc['iterations']) if 'iterations' in net._ppc else -1))
        except Exception as e:
            out.append(dict(cfg_id=c, pp_conv=False, pp_loss_kw=np.nan, pp_vmin=np.nan, pp_iterations=-1))
    pd.DataFrame(out).to_csv(sys.argv[2], index=False)
    print('pandapower', pp.__version__, 'configs', len(out), 'converged', sum(r['pp_conv'] for r in out))
