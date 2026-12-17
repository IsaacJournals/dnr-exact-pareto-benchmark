import re, sys, numpy as np, itertools, networkx as nx, time
def load(fn):
    s=open(fn).read()
    def mat(name):
        m=re.search(r'mpc\.'+name+r'\s*=\s*\[(.*?)\];',s,re.S).group(1)
        rows=[]
        for line in m.split('\n'):
            line=line.split('%')[0].strip().rstrip(';').strip()
            if line: rows.append([float(v) for v in line.split()])
        return np.array(rows)
    base=float(re.search(r'mpc\.baseMVA\s*=\s*([\d.]+)',s).group(1))
    bus=mat('bus'); br=mat('branch')
    kwunits = 'kW' in s.split('mpc.bus')[1][:400]
    return base,bus,br,kwunits,s
def setup(fn):
    base,bus,br,kw,s=load(fn)
    ids={int(b):i for i,b in enumerate(bus[:,0])}
    P=bus[:,2].copy();Q=bus[:,3].copy()
    if kw: P/=1000;Q/=1000
    # impedance: check if ohms conversion at end of file
    r=br[:,2].copy();x=br[:,3].copy()
    Vb=bus[0,9]
    if 'ohm' in s.lower() and ('Vbase' in s or 'convert' in s.lower()):
        pass
    fb=np.array([ids[int(a)] for a in br[:,0]]);tb=np.array([ids[int(a)] for a in br[:,1]])
    st=br[:,10].astype(int)
    slack=[i for i in range(len(bus)) if bus[i,1]==3]
    return dict(base=base,P=P/base,Q=Q/base,r=r,x=x,fb=fb,tb=tb,st=st,slack=slack,nb=len(bus),raw=s)
def prep(fn):
    d=setup(fn); base=d['base']*1e6; Vb=12.66e3
    m=re.search(r'mpc\.bus\s*=\s*\[(.*?)\];',d['raw'],re.S)
    Vb=load(fn)[1][0,9]*1e3
    Zb=Vb**2/base; d['z']=(d['r']+1j*d['x'])/Zb; d['rpu']=d['r']/Zb
    # merge slack
    S0=d['slack'][0]; mp={i:(S0 if i in d['slack'] else i) for i in range(d['nb'])}
    d['fb']=np.array([mp[i] for i in d['fb']]); d['tb']=np.array([mp[i] for i in d['tb']]); d['S0']=S0
    d['S']=d['P']+1j*d['Q']; d['nodes']=sorted(set(mp.values()))
    return d
def pf(d,closed):
    adj={i:[] for i in d['nodes']}
    for k in closed: adj[d['fb'][k]].append((d['tb'][k],k)); adj[d['tb'][k]].append((d['fb'][k],k))
    s0=d['S0']; order=[s0]; par={s0:(None,None)}
    for u in order:
        for v,k in adj[u]:
            if v not in par: par[v]=(u,k); order.append(v)
    if len(order)!=len(d['nodes']): return None
    V=np.ones(d['nb'],complex); S=d['S']
    for it in range(50):
        Inode=np.conj(S/V); Ib={}
        Inode=Inode.copy()
        for v in reversed(order[1:]):
            u,k=par[v]; Ib[k]=Inode[v]; Inode[u]+=Inode[v]
        Vn=V.copy()
        for v in order[1:]:
            u,k=par[v]; Vn[v]=Vn[u]-d['z'][k]*Ib[k]
        if np.max(abs(Vn-V))<1e-10: V=Vn;break
        V=Vn
    else: return None
    loss=sum(abs(Ib[k])**2*d['rpu'][k] for k in Ib)*d['base']*1000
    return loss, min(abs(V[i]) for i in d['nodes'])
def is_tree(d,closed):
    p={i:i for i in d['nodes']}
    def f(a):
        while p[a]!=a: p[a]=p[p[a]]; a=p[a]
        return a
    for k in closed:
        a,b=f(d['fb'][k]),f(d['tb'][k])
        if a==b: return False
        p[a]=b
    return len(closed)==len(d['nodes'])-1
def loops(d):
    G=nx.MultiGraph()
    for k in range(len(d['fb'])): G.add_edge(d['fb'][k],d['tb'][k],key=k)
    T=nx.Graph(); 
    for k in range(len(d['fb'])):
        if d['st'][k]==1: T.add_edge(d['fb'][k],d['tb'][k],k=k)
    res=[]
    for k in range(len(d['fb'])):
        if d['st'][k]==0:
            path=nx.shortest_path(T,d['fb'][k],d['tb'][k])
            res.append(sorted([T[a][b]['k'] for a,b in zip(path,path[1:])]+[k]))
    return res
def enumerate_opt(d):
    L=len(d['fb']); lp=loops(d); print('loop sizes',[len(l) for l in lp], 'product', np.prod([len(l) for l in lp]))
    best=[]; seen=set(); t=time.time(); n=0
    for combo in itertools.product(*lp):
        o=frozenset(combo)
        if len(o)<len(lp) or o in seen: continue
        seen.add(o); closed=[k for k in range(L) if k not in o]
        if not is_tree(d,closed): continue
        r=pf(d,closed); n+=1
        if r: best.append((r[0],r[1],sorted(c+1 for c in o)))
    best.sort(); print('radial configs',n,'time',round(time.time()-t)); return best
if __name__=='__main__':
    d=prep(sys.argv[1]); L=len(d['fb'])
    print('base',pf(d,[k for k in range(L) if d['st'][k]==1]))
    b=enumerate_opt(d)
    for x in b[:5]: print(round(x[0],2),round(x[1],4),x[2])
    if len(sys.argv)>2:
        o=[int(v)-1 for v in sys.argv[2].split(',')]; cl=[k for k in range(L) if k not in o]
        print('claimed',sys.argv[2],'radial',is_tree(d,cl),pf(d,cl) if is_tree(d,cl) else '')
