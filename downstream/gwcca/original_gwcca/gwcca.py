"""GW-CCA transfer evaluator (standalone, CPU, no GNN, no labels). Definition in PASS_RULES.md.

Evaluator(A_real, X_real, k).score(A, X, d) -> float in (-inf, 1]; 1 = the candidate's top-d directions are as good on the real graph as the real graph's own.
"""
import numpy as np
import scipy.sparse as sp

FLOOR = 1e-10


def row_normalise(A):
    """P = D^-1 A, diagonal removed, zero rows for isolated nodes. Edge weights only matter relatively."""
    A = sp.csr_matrix(A, dtype=np.float64).copy()
    A.setdiag(0); A.eliminate_zeros()
    d = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.where(d > 0, 1.0 / np.maximum(d, 1e-300), 0.0)) @ A


def inv_sqrt(M, floor=FLOOR):
    """Symmetric inverse square root; eigenvalues below floor*max are clamped (numerical floor only)."""
    w, V = np.linalg.eigh((M + M.T) / 2)
    w = np.maximum(w, floor * max(w.max(), 1e-300))
    return (V / np.sqrt(w)) @ V.T


def view_stats(A, Z):
    """Z centred by its own mean; C = Z'Z/n, T = Z' P Z/n (both views = Z)."""
    Z = np.asarray(Z, dtype=np.float64); Z = Z - Z.mean(0)
    P = row_normalise(A); n = len(Z)
    return Z.T @ Z / n, Z.T @ (P @ Z) / n


class Evaluator:
    def __init__(self, A_real, X_real, k=32, ridge=0.1):
        self.k, self.ridge = k, ridge
        X = X_real.toarray() if sp.issparse(X_real) else np.asarray(X_real, dtype=np.float64)
        self.mu = X.mean(0)
        Xc = X - self.mu
        if min(Xc.shape) <= 2000:
            self.V = np.linalg.svd(Xc, full_matrices=False)[2][:k].T
        else:
            from sklearn.utils.extmath import randomized_svd
            self.V = randomized_svd(Xc, k, n_iter=7, random_state=0)[2].T
        self.Z = Xc @ self.V
        self.C, self.T = view_stats(A_real, self.Z)
        self.Cis = inv_sqrt(self.C)
        self.K = self.Cis @ self.T @ self.Cis
        self.sv = np.linalg.svd(self.K, compute_uv=False)  # real optimum
        w, V = np.linalg.eigh((self.C + self.C.T) / 2); self.Chalf = (V * np.sqrt(np.maximum(w, 0))) @ V.T  # same real C as in K
        self.fro2 = float((self.K ** 2).sum())

    def project(self, X):
        X = X.toarray() if sp.issparse(X) else np.asarray(X, dtype=np.float64)
        return (X - self.mu) @ self.V

    def best(self, d):
        return float(self.sv[:d].sum())

    def fit(self, A, Z, d):
        """Projections W, H (k x d) learned on the candidate (ridge), or None if it has no usable edges."""
        C, T = view_stats(A, Z); k = C.shape[0]
        if np.abs(T).max() <= 1e-12 * max(np.trace(C), 1e-300):
            return None
        Cl = C + self.ridge * np.trace(C) / k * np.eye(k)
        Cis = inv_sqrt(Cl)
        U, s, Vt = np.linalg.svd(Cis @ T @ Cis)
        return Cis @ U[:, :d], Cis @ Vt[:d].T, s[:d]

    def gap(self, d):
        """sigma_d - sigma_{d+1} of the real graph (stability of the top-d subspace)."""
        return float(self.sv[d - 1] - (self.sv[d] if d < len(self.sv) else 0.0))

    def scores_projected(self, A, Z, d=4):
        """(S1, S2). S1 = trace score (PASS_RULES.md). S2 = chance-corrected subspace score (PASS_RULES_S2.md):
        U = orthonormal basis of C_r^1/2 W, S2 = ||U'K||_F^2 / sum_{i<=d} sigma_i^2, corrected by c = (d/k)||K||_F^2 / sum_{i<=d} sigma_i^2."""
        f = self.fit(A, Z, d)
        if f is None:
            return 0.0, 0.0
        W, H, _ = f
        W1 = W @ inv_sqrt(W.T @ self.C @ W); H1 = H @ inv_sqrt(H.T @ self.C @ H)   # re-whiten on the real graph
        s1 = float(np.trace(W1.T @ self.T @ H1) / self.best(d))
        top = float((self.sv[:d] ** 2).sum()); c = d / self.k * self.fro2 / top
        Q = np.linalg.qr(self.Chalf @ W)[0]
        s2 = (float(((Q.T @ self.K) ** 2).sum()) / top - c) / (1 - c)
        return s1, float(s2)

    def score_projected(self, A, Z, d=4):
        return self.scores_projected(A, Z, d)[0]

    def scores(self, A, X, d=4):
        return self.scores_projected(A, self.project(X), d)

    def score(self, A, X, d=4):
        return self.score_projected(A, self.project(X), d)
