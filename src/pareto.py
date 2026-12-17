"""Exact non-dominated filtering (minimisation) on discrete objective tables."""
import numpy as np

DEC = {'loss_kw': 6, 'ENS': 6, 'SAIDI': 9, 'SAIFI': 9, 'vmin': 9}

def round_obj(name, x):
    key = name.split('_')[0] if not name.startswith('loss') else 'loss_kw'
    return np.round(np.asarray(x, float), DEC.get(key, 9))

def nondominated_unique(F):
    """F: (n,k) array of (already rounded) objective vectors.
    Returns (U, inv, nd): unique rows U, inverse map, boolean mask over U of non-dominated rows."""
    U, inv = np.unique(F, axis=0, return_inverse=True)  # lexicographically sorted
    inv = inv.ravel(); n, k = U.shape; nd = np.zeros(n, bool)
    if k == 2:
        best = np.inf
        for i in range(n):
            if U[i, 1] < best:
                nd[i] = True; best = U[i, 1]
        return U, inv, nd
    front = np.empty((0, k))
    for i in range(n):
        p = U[i]
        if front.shape[0] and np.any(np.all(front <= p, 1)):
            continue
        nd[i] = True; front = np.vstack([front, p])
    return U, inv, nd

def nondominated_mask_small(F):
    """O(n^2) mask for small sets (archives). Duplicates are all kept."""
    F = np.asarray(F, float); n = len(F)
    if n == 0: return np.zeros(0, bool)
    le = np.all(F[:, None, :] <= F[None, :, :], 2); lt = np.any(F[:, None, :] < F[None, :, :], 2)
    dom = le & lt  # dom[i,j]: i dominates j
    return ~dom.any(0)
