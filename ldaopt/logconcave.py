"""Log-concave maximum likelihood estimator in R^d (Cule, Samworth and Stewart, 2010).

The objective is sigma(y) = -(1/n) sum_i y_i + int exp(hbar_y), where hbar_y is the tent
function, the least concave function with hbar_y(x_i) >= y_i. The integral over each simplex
of the triangulation is d! |T| e[y_0, ..., y_d], a divided difference of exp, computed stably
as an entry of the exponential of the bidiagonal Opitz matrix; the gradient uses a repeated node.
"""
import time
import numpy as np
from scipy.spatial import ConvexHull
from scipy.linalg import expm
from scipy.optimize import minimize


def _dd_exp(Y):
    """Divided differences of exp at the nodes in each row of Y, shape (m, k) -> (m,)."""
    m, k = Y.shape; M = np.zeros((m, k, k)); idx = np.arange(k)
    M[:, idx, idx] = Y; M[:, idx[:-1], idx[1:]] = 1.0
    return expm(M)[:, 0, k - 1]


class LogConcaveND:
    """fit(X) computes the estimator; logpdf(Z) evaluates its log-density (-inf outside the
    convex hull of the data); sample(m, rng) draws exact samples."""

    def _facets(self, y):
        H = ConvexHull(np.column_stack([self.X, y]))
        up = H.equations[:, -2] > 1e-12
        return H.simplices[up], H.equations[up]

    def _obj(self, y):
        X = self.X; n, d = X.shape; F, _ = self._facets(y)
        V = X[F]; D = np.abs(np.linalg.det(V[:, 1:, :] - V[:, :1, :]))
        Y = y[F]; c = Y.max(); Ys = Y - c
        I = np.sum(D * _dd_exp(Ys)) * np.exp(c)
        G = np.zeros(n)
        for j in range(d + 1):
            g = D * _dd_exp(np.column_stack([Ys, Ys[:, j]])) * np.exp(c); np.add.at(G, F[:, j], g)
        return -y.mean() + I, -np.ones(n) / n + G

    def fit(self, X, maxiter=3000):
        t0 = time.time(); X = np.asarray(X, float); self.X = X
        m = X.mean(0); S = np.cov(X.T); Si = np.linalg.inv(S); r = X - m
        y0 = -0.5 * np.einsum('ij,jk,ik->i', r, Si, r) - 0.5 * np.linalg.slogdet(2 * np.pi * S)[1]
        res = minimize(self._obj, y0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=4 * maxiter, gtol=1e-10, ftol=1e-14))
        y = res.x; I = self._obj(y)[0] + y.mean(); self.res = res
        self._set(y - np.log(I)); self.time = time.time() - t0
        return self

    @classmethod
    def from_values(cls, X, y):
        """Rebuild a fitted estimator from the data points and the fitted log-density values."""
        f = cls(); f.X = np.asarray(X, float); f._set(np.asarray(y, float)); return f

    def _set(self, y):
        self.y = y; d = self.X.shape[1]
        F, E = self._facets(y)
        self.A = -E[:, :d] / E[:, d:d + 1]; self.b = -E[:, d + 1] / E[:, d]
        self.hullX = ConvexHull(self.X).equations; self.F = F

    def logpdf(self, Z, chunk=4000):
        Z = np.asarray(Z, float); out = np.empty(len(Z))
        for s in range(0, len(Z), chunk):
            z = Z[s:s + chunk]; v = (z @ self.A.T + self.b).min(1)
            inside = (z @ self.hullX[:, :-1].T + self.hullX[:, -1]).max(1) <= 1e-9
            v[~inside] = -np.inf; out[s:s + chunk] = v
        return out

    def sample(self, m, rng):
        """Exact sampling: a simplex is drawn with probability proportional to its volume times
        the largest value of the density on it; a uniform point in it is accepted with
        probability equal to the ratio of the density to that largest value."""
        X = self.X; F = self.F; V = X[F]; d = X.shape[1]
        D = np.abs(np.linalg.det(V[:, 1:, :] - V[:, :1, :])); Y = self.y[F]
        env = D * np.exp(Y.max(1) - Y.max()); p = env / env.sum(); out = []; need = m
        while need > 0:
            t = rng.choice(len(F), size=2 * need, p=p); W = rng.dirichlet(np.ones(d + 1), size=2 * need)
            l = (W * Y[t]).sum(1); acc = rng.random(2 * need) < np.exp(l - Y[t].max(1))
            pts = np.einsum('ij,ijk->ik', W[acc], V[t[acc]]); out.append(pts); need -= len(pts)
        return np.vstack(out)[:m]
