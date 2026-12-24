import numpy as np, scipy.sparse as sp
def smooth_embed(ev, A, Z):
    n = A.shape[0]; d = np.asarray(A.sum(1)).ravel(); dis = np.where(d > 0, d ** -.5, 0)
    An = sp.diags(dis) @ (A + sp.eye(n)) @ sp.diags(dis)
    return An @ (An @ Z)
def coarsen(lab, m, A, Z):
    n = len(lab); Pm = sp.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, m))
    cnt = np.asarray(Pm.sum(0)).ravel(); Ac = (Pm.T @ A @ Pm).toarray(); np.fill_diagonal(Ac, 0)
    return Ac, np.asarray((Pm.T @ Z) / np.maximum(cnt, 1)[:, None])   # cluster-mean features (PCA space; projection is linear so this equals projecting the mean)
def variants(rng, Ac, Zc):
    m = len(Ac); iu = np.triu_indices(m, 1); R = np.zeros((m, m)); R[iu] = rng.permutation(Ac[iu])
    return {'faithful': (Ac, Zc), 'shuffled_feat': (Ac, Zc[rng.permutation(m)]), 'scrambled_edge': (R + R.T, Zc), 'no_edge': (np.zeros((m, m)), Zc)}
def damage(rng, A, Z, kind, f, sigma):
    n = A.shape[0]
    if kind in ('delete', 'rewire'):
        U = sp.triu(A, 1).tocoo(); drop = rng.random(len(U.data)) < f
        r, c = U.row[~drop], U.col[~drop]
        if kind == 'rewire' and drop.sum():
            k = int(drop.sum()); a = rng.integers(n, size=k); b = rng.integers(n, size=k); ok = a != b
            r = np.r_[r, a[ok]]; c = np.r_[c, b[ok]]
        B = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); return ((B + B.T) > 0).astype(float).tocsr(), Z
    Z = Z.copy()
    if kind == 'shuffle':
        idx = np.where(rng.random(n) < f)[0]; Z[idx] = Z[rng.permutation(idx)]
    if kind == 'noise': Z = Z + rng.normal(size=Z.shape) * f * sigma
    return A, Z
