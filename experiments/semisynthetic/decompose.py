"""Section 5.3: direction error and nonlinearity error of LDA on the estimated shapes, equal priors.

The shapes are centrally symmetric and log-concave, so every projection is symmetric and unimodal and,
with equal priors, the best threshold along any direction u is the midpoint. The error of the rule
u'(x - delta/2) > 0 is R(u); the best linear rule minimizes R(u) over the sphere. The loss of LDA splits
into a direction error, R(w_LDA) - min R, and a nonlinearity error, min R - Bayes error.

By central symmetry R(u) = P(u'X_0 > u'delta/2), and the Bayes error is P(f(X_0 - delta) > f(X_0)), so
samples of class 0 suffice. The minimizing direction is chosen on a selection sample of 10^6 points and
all errors are evaluated on an independent sample of 10^6 points; the selection error is also reported.
The LDA direction is the one of evaluate.py. Writes results/decomposition.json."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
WORLDS = os.environ.get("WORLDS_DIR", os.path.join(HERE, "worlds"))
import numpy as np
from ldaopt import LogConcaveND
from build_worlds import DATASETS
M = 1_000_000


def fibonacci(m):
    i = np.arange(m) + 0.5; phi = np.arccos(1 - 2 * i / m); th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def errors(U, Z0, delta, chunk=200):
    """R(u) = P(u'X_0 > u'delta/2) for each row u of U: by central symmetry of the shape the two
    classes have the same error, so class-0 points Z0 suffice."""
    out = np.empty(len(U))
    for s in range(0, len(U), chunk):
        u = U[s:s + chunk].T; out[s:s + chunk] = (Z0 @ u > (delta @ u) / 2).mean(0)
    return out


def best_direction(Z0, delta, rng):
    U = fibonacci(20000); U = U[U @ delta > 0]
    e = errors(U, Z0[:min(200000, len(Z0))], delta); u = U[np.argmin(e)]; best = errors(u[None], Z0, delta)[0]; step = 0.08
    for _ in range(7):                                   # local refinement on the full selection sample
        C = u + step * rng.standard_normal((600, 3)); C /= np.linalg.norm(C, axis=1, keepdims=True)
        C = np.vstack([u, C]); ec = errors(C, Z0, delta)
        if ec.min() <= best: u, best = C[np.argmin(ec)], ec.min()
        step /= 2
    return u, best


def decompose(name, M=M, n_eq=100000, n_cov=400000):
    W = np.load(os.path.join(WORLDS, f"{name}.npz"))
    f = LogConcaveND.from_values(W["X"], W["logf"]); delta = W["delta"]
    # LDA direction exactly as in evaluate.py (equal priors)
    rng = np.random.default_rng(7); N = n_eq
    f.sample(N, rng); f.sample(N, rng)
    S = np.cov(f.sample(n_cov, rng).T); w = np.linalg.solve(S, delta); w /= np.linalg.norm(w)
    # selection and evaluation samples of class 0, 10^6 points each
    g = np.random.default_rng(21); A0 = f.sample(M, g); T0 = f.sample(M, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = f.logpdf(T0 - delta) - f.logpdf(T0)
    bayes = float(np.mean(s > 0))                      # Bayes error, by symmetry from class 0 alone
    lda = float(errors(w[None], T0, delta)[0])
    u, sel = best_direction(A0, delta, g)
    lin = float(errors(u[None], T0, delta)[0])
    ang = float(np.degrees(np.arccos(np.clip(abs(u @ w), -1, 1))))
    return dict(dataset=name, bayes=bayes, lda=lda, best_linear=lin, best_linear_selection=float(sel),
                direction_error=lda - lin, nonlinearity_error=lin - bayes, angle_deg=ang, u=u.tolist(), w=w.tolist())


if __name__ == "__main__":
    res = []
    for n in (sys.argv[1:] or DATASETS):
        r = decompose(n); res.append(r)
        print(f"{n:26s} Bayes {r['bayes']:.4f}  LDA {r['lda']:.4f}  best linear {r['best_linear']:.4f} "
              f"(selection {r['best_linear_selection']:.4f})  direction {1e3*r['direction_error']:5.1f}  "
              f"nonlinearity {1e3*r['nonlinearity_error']:5.1f}  angle {r['angle_deg']:4.1f} deg", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "decomposition.json"), "w"), indent=1)
