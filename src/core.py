"""Core model: feeders, exhaustive radial enumeration, batched power flow, reliability.

Reuses dnr.py / feeders.py (copied unmodified from the sibling repository) for the
MATPOWER loader and the 69-bus tie-line data.
"""
import os, sys, itertools, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dnr, feeders  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), 'data')

# ---------------------------------------------------------------- feeders
def load_feeder(name):
    cwd = os.getcwd(); os.chdir(DATA)
    try:
        d = feeders.load(name)
    finally:
        os.chdir(cwd)
    d['name'] = name
    return d

# ---------------------------------------------------------------- reliability parameter sets
REL_SETS = {
    # R0 (base): lambda linear in |Z| between 0.1 and 0.4 f/yr (Gautam, Bhusal & Benidris,
    # arXiv:2305.01180), repair 6 h (same source), switching/isolation 1 h, customers ~ load
    'R0': dict(lam='zlin', lam_lo=0.1, lam_hi=0.4, rep=6.0, sw=1.0, cust='load10'),
    # R1: uniform lambda = 0.25 f/yr on every branch, otherwise as R0
    'R1': dict(lam='uniform', lam_val=0.25, rep=6.0, sw=1.0, cust='load10'),
    # R2: lambda proportional to resistance (length proxy), mean 0.1 f/yr, repair 5 h,
    # switching 0.5 h, one customer per load bus
    'R2': dict(lam='rprop', lam_mean=0.1, rep=5.0, sw=0.5, cust='one'),
}

def rel_params(d, key):
    p = REL_SETS[key]; L = d['L']
    zab = np.abs(d['z']); r = d['rpu']
    if p['lam'] == 'zlin':
        lam = p['lam_lo'] + (p['lam_hi'] - p['lam_lo']) * (zab - zab.min()) / (zab.max() - zab.min())
    elif p['lam'] == 'uniform':
        lam = np.full(L, p['lam_val'])
    elif p['lam'] == 'rprop':
        lam = r / r.mean() * p['lam_mean']
    rep = np.full(L, p['rep']); sw = p['sw']
    Pkw = d['P'].real * d['base'] * 1000.0  # bus active load, kW
    if p['cust'] == 'load10':
        N = np.where(Pkw > 0, np.maximum(1, np.round(Pkw / 10.0)), 0.0)
    else:
        N = np.where(Pkw > 0, 1.0, 0.0)
    return lam, rep, sw, Pkw, N

# ---------------------------------------------------------------- enumeration
def cyclomatic(d):
    return d['L'] - (len(d['nodes']) - 1)

def fundamental_cycle_matrix(d):
    """m x L 0/1 matrix: row j = fundamental loop j (w.r.t. the base tree)."""
    m = cyclomatic(d); B = np.zeros((m, d['L']), np.uint8)
    for j, lp in enumerate(d['lp']):
        B[j, lp] = 1
    return B

def gf2_full_rank(M):
    """M: (N,m,m) uint8. Returns bool (N,) full rank over GF(2)."""
    M = M.copy(); N, m, _ = M.shape; ok = np.ones(N, bool); ar = np.arange(N)
    for c in range(m):
        sub = M[:, c:, c]
        has = sub.any(1); ok &= has
        piv = c + sub.argmax(1)
        rowp = M[ar, piv].copy(); rowc = M[ar, c].copy()
        M[ar, c] = rowp; M[ar, piv] = rowc
        elim = M[:, :, c].copy(); elim[:, c] = 0
        M ^= (elim[:, :, None] & M[:, c, :][:, None, :])
    return ok

def enumerate_cotrees(d):
    """All open-switch sets (cotrees) of size m. A set O of m edges is a cotree iff the
    m x m submatrix B[:,O] of the fundamental cycle matrix is nonsingular over GF(2).
    Candidates: all m-subsets of the non-bridge edges (edges lying on at least one loop)."""
    B = fundamental_cycle_matrix(d); m = B.shape[0]
    cand_edges = np.where(B.any(0))[0]
    combos = np.array(list(itertools.combinations(cand_edges, m)), dtype=np.int16)
    out = []
    for s in range(0, len(combos), 500000):
        C = combos[s:s + 500000]
        M = B[:, C].transpose(1, 0, 2)  # (N, m rows, m cols)
        out.append(C[gf2_full_rank(M)])
    return np.concatenate(out), len(combos)

def is_tree_uf(d, opens):
    closed = [k for k in range(d['L']) if k not in set(opens)]
    return dnr.is_tree(d, closed)

# ---------------------------------------------------------------- matrix tree theorem
def bareiss_det(A):
    A = [list(map(int, row)) for row in A]; n = len(A); sign = 1; prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    A[k], A[i] = A[i], A[k]; sign = -sign; break
            else:
                return 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return sign * A[-1][-1]

def spanning_tree_count(fb, tb, nodes):
    idx = {v: i for i, v in enumerate(nodes)}; n = len(nodes)
    Lap = np.zeros((n, n), dtype=object)
    for a, b in zip(fb, tb):
        a, b = idx[a], idx[b]
        if a == b: continue
        Lap[a, a] += 1; Lap[b, b] += 1; Lap[a, b] -= 1; Lap[b, a] -= 1
    return bareiss_det(Lap[1:, 1:].tolist())

# ---------------------------------------------------------------- batched evaluation
def evaluate_batch(d, opens, rel_keys=('R0', 'R1', 'R2'), tol=1e-10, maxit=500):
    """opens: (B,m) int array of open branch indices (0-based) forming cotrees.
    Returns dict of arrays: loss_kw, vmin, conv, iters, and ENS/SAIDI/SAIFI per rel set."""
    Bn = len(opens); L = d['L']; S0 = d['S0']
    nonroot = [v for v in d['nodes'] if v != S0]; col = {v: i for i, v in enumerate(nonroot)}
    n1 = len(nonroot)
    closed_mask = np.ones((Bn, L), bool); closed_mask[np.arange(Bn)[:, None], opens] = False
    closed = np.nonzero(closed_mask)[1].reshape(Bn, L - opens.shape[1])  # (B, n1) sorted
    assert closed.shape[1] == n1
    # reduced incidence A (B, branch, node)
    A = np.zeros((Bn, n1, n1))
    fb = d['fb'][closed]; tb = d['tb'][closed]
    bi = np.arange(Bn)[:, None]; ri = np.arange(n1)[None, :]
    fcol = np.vectorize(lambda v: col.get(v, -1))(fb); tcol = np.vectorize(lambda v: col.get(v, -1))(tb)
    mf = fcol >= 0; mt = tcol >= 0
    A[np.broadcast_to(bi, fb.shape)[mf], np.broadcast_to(ri, fb.shape)[mf], fcol[mf]] = 1.0
    A[np.broadcast_to(bi, tb.shape)[mt], np.broadcast_to(ri, tb.shape)[mt], tcol[mt]] = -1.0
    Dm = np.abs(np.rint(np.linalg.inv(A.transpose(0, 2, 1))))  # (B, branch, node) downstream 0/1
    z = d['z'][closed]; rpu = d['rpu'][closed]
    S = d['S'][nonroot][None, :].repeat(Bn, 0)
    V = np.ones((Bn, n1), complex); conv = np.zeros(Bn, bool); iters = np.full(Bn, maxit)
    active = np.ones(Bn, bool)
    for it in range(maxit):
        a = np.nonzero(active)[0]
        if len(a) == 0: break
        Da = Dm[a]; Va = V[a]
        Inode = np.conj(S[a] / Va)
        Ib = np.einsum('bkn,bn->bk', Da, Inode)
        Vn = 1.0 - np.einsum('bkn,bk->bn', Da, z[a] * Ib)
        err = np.max(np.abs(Vn - Va), 1)
        bad = ~np.isfinite(err) | (np.min(np.abs(Vn), 1) < 0.05)
        newly = (err < tol) & ~bad
        V[a] = np.where(bad[:, None], Va, Vn)
        conv[a[newly]] = True; iters[a[newly]] = it + 1
        active[a[newly | bad]] = False
    Inode = np.conj(S / V); Ib = np.einsum('bkn,bn->bk', Dm, Inode)
    loss = np.sum(np.abs(Ib) ** 2 * rpu, 1) * d['base'] * 1000.0
    vmin = np.min(np.abs(V), 1)
    loss[~conv] = np.nan; vmin[~conv] = np.nan
    out = dict(loss_kw=loss, vmin=vmin, conv=conv, iters=iters)
    for key in rel_keys:
        lam, rep, sw, Pkw, N = rel_params(d, key)
        lamc = lam[closed]; Lam = lamc.sum(1)
        w = lamc * (rep[closed] - sw)                       # (B, branch)
        U = sw * Lam[:, None] + np.einsum('bk,bkn->bn', w, Dm)  # (B, nonroot nodes) h/yr
        Pn = Pkw[nonroot]; Nn = N[nonroot]
        out[f'ENS_{key}'] = U @ Pn if U.ndim == 1 else (U * Pn).sum(1)   # kWh/yr
        out[f'SAIDI_{key}'] = (U * Nn).sum(1) / Nn.sum()                  # h/cust.yr
        out[f'SAIFI_{key}'] = Lam                                         # int/cust.yr
    return out
