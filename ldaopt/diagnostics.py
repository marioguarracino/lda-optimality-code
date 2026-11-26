"""Diagnostics of Section 5: permutation test of a common shape and test of ellipticity."""
import numpy as np


def residuals(X, y):
    """Class-centred residuals, class 0 first."""
    return np.vstack([X[y == k] - X[y == k].mean(0) for k in (0, 1)])


def _energy(R, g):
    a, b = g == 0, g == 1
    A = R[a] - R[a].mean(0); Bm = R[b] - R[b].mean(0)
    d = lambda U, V: np.sqrt(((U[:, None, :] - V[None, :, :]) ** 2).sum(-1)).mean()
    return 2 * d(A, Bm) - d(A, A) - d(Bm, Bm)


def _prep(X, y):
    R = residuals(X, y)
    g = np.r_[np.zeros((y == 0).sum()), np.ones((y == 1).sum())]
    return R / R.std(0), g


def energy_shift_test(X, y, B=199, rng=None):
    """Permutation test of a common shape.

    Energy statistic between the centred residuals of the two classes; each permutation
    of the labels centres the permuted groups again. Returns (statistic, p-value)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    R, g = _prep(X, y)
    t0 = _energy(R, g)
    cnt = sum(_energy(R, rng.permutation(g)) >= t0 for _ in range(B))
    return t0, (cnt + 1) / (B + 1)


def energy_homogeneity(X, y, B=999, rng=None):
    """Permutation test of a common shape and size-free distance from it.

    Returns (T, p, H_c): the energy statistic T, its permutation p-value, and the coefficient of
    inhomogeneity H = T / (2 * mean distance between the two groups), corrected for its bias by
    subtracting the mean of T under permutation. H lies in [0, 1] and its population version is
    zero exactly when the two residual distributions coincide (Szekely and Rizzo)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    R, g = _prep(X, y)
    a, b = g == 0, g == 1; A = R[a] - R[a].mean(0); Bm = R[b] - R[b].mean(0)
    cross = np.sqrt(((A[:, None, :] - Bm[None, :, :]) ** 2).sum(-1)).mean()
    t0 = _energy(R, g); T = np.array([_energy(R, rng.permutation(g)) for _ in range(B)])
    return float(t0), float((np.sum(T >= t0) + 1) / (B + 1)), float((t0 - T.mean()) / (2 * cross))


def energy_z(X, y, B=199, rng=None):
    """Energy statistic standardized by its permutation distribution (Section 5.3)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    R, g = _prep(X, y)
    t0 = _energy(R, g)
    T = np.array([_energy(R, rng.permutation(g)) for _ in range(B)])
    return float((t0 - T.mean()) / T.std())


def _whiten(Z):
    Z = Z - Z.mean(0); w, V = np.linalg.eigh(np.cov(Z.T))
    return Z @ V @ np.diag(w ** -0.5) @ V.T


def _cvm(Z, U):
    """Mean over directions of the Cramer-von Mises distance between each projection
    and the pooled projections."""
    P = Z @ U.T; allp = np.sort(P.ravel()); N = len(allp); T = 0.0
    for m in range(P.shape[1]):
        x = np.sort(P[:, m]); F = np.searchsorted(allp, x, side="right") / N
        T += np.mean((F - (np.arange(1, len(x) + 1) - 0.5) / len(x)) ** 2)
    return T / P.shape[1]


def ellipticity_test(R, B=199, M=60, seed=0):
    """Test of ellipticity of the residuals R.

    After whitening, an elliptical law is spherical, so all projections have the same law.
    The statistic compares M fixed random projections; it is calibrated by keeping the radii
    and redrawing the directions uniformly on the sphere. Returns (statistic, p-value)."""
    rng = np.random.default_rng(seed); p = R.shape[1]
    U = rng.standard_normal((M, p)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    Z = _whiten(R); t0 = _cvm(Z, U); r = np.linalg.norm(Z, axis=1); cnt = 0
    for _ in range(B):
        th = rng.standard_normal(Z.shape); th /= np.linalg.norm(th, axis=1, keepdims=True)
        cnt += _cvm(_whiten(r[:, None] * th), U) >= t0
    return t0, (cnt + 1) / (B + 1)
