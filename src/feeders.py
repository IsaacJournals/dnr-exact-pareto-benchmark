import sys; sys.path.insert(0,'.')
import dnr, numpy as np
def load(name):
    if name=='16': d=dnr.prep('case16ci.m')
    elif name=='33': d=dnr.prep('case33bw.m')
    elif name=='69':
        d=dnr.prep('case69.m')
        ties=[(11,43,.5,.5),(13,21,.5,.5),(15,46,1,1),(50,59,2,2),(27,65,1,1)]
        Zb=(12.66e3)**2/(d['base']*1e6)
        for a,b,r,x in ties:
            d['fb']=np.append(d['fb'],a-1); d['tb']=np.append(d['tb'],b-1); d['st']=np.append(d['st'],0)
            d['z']=np.append(d['z'],(r+1j*x)/Zb); d['rpu']=np.append(d['rpu'],r/Zb)
    d['L']=len(d['fb']); d['lp']=dnr.loops(d)
    return d
