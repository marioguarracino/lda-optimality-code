"""Section 5.3: threshold, direction and nonlinearity error of LDA on the estimated shapes, observed priors.

A linear rule assigns x to class 1 when u'x > c. With X_1 = X_0 + delta and a centrally symmetric shape,
    R(u, c) = pi0 P(u'X_0 > c) + pi1 P(u'X_0 > u'delta - c),
and the Bayes error is pi0 P(s(X_0) > -l) + pi1 P(s(X_0) > l), with s(x) = log f(x - delta) - log f(x)
and l = log(pi1/pi0), so samples of class 0 suffice. The loss of LDA, R(w, c_LDA) - Bayes, splits into
    threshold error     R(w, c_LDA) - min_c R(w, c)
    direction error     min_c R(w, c) - min_{u,c} R(u, c)
    nonlinearity error  min_{u,c} R(u, c) - Bayes,
where w is the Fisher direction and c_LDA = w'delta/2 - l. With equal priors the threshold error vanishes
and the split reduces to the one of decompose.py. For an elliptical shape the direction error vanishes for
any priors: u'X_0 has the law of sqrt(u'Su) Z, so min_c R(u, c) depends on u only through
u'delta / sqrt(u'Su), and decreases in it.

The best rule is chosen on a selection sample of 10^6 points; all errors are evaluated on an independent
sample of 10^6 points. Writes results/decomposition_priors.json.
Usage: python decompose_priors.py [--equal] [name ...]"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
WORLDS = os.environ.get("WORLDS_DIR", os.path.join(HERE, "worlds"))
import numpy as np
from ldaopt import LogConcaveND
from decompose import fibonacci
DATASETS = ["credit_approval_germany", "profb", "bupa", "horse_colic_surgery", "hypothyroid", "dis"]
M = 1_000_000


def surv(p, t):
    """P(U > t) for the sorted sample p, at each t."""
    return 1.0 - np.searchsorted(p, t, side="right") / len(p)


def risk(p, m, c, pi1):
    return (1 - pi1) * surv(p, c) + pi1 * surv(p, m - c)


def best_threshold(p, m, pi1):
    """min over c of R(u, c), for the sorted projections p and m = u'delta; returns (c, R)."""
    sd = p[len(p) * 84 // 100] - p[len(p) * 16 // 100]
    lo, hi = min(p[0], m - p[-1]), max(p[-1], m - p[0])
    lo, hi = max(lo, -4 * sd), min(hi, m + 4 * sd)
    for _ in range(3):
        C = np.linspace(lo, hi, 801); r = risk(p, m, C, pi1); k = int(np.argmin(r))
        step = C[1] - C[0]; lo, hi = C[k] - 2 * step, C[k] + 2 * step
    return float(C[k]), float(r[k])


def best_rule(Z0, delta, pi1, rng):
    def value(u, Z):
        return best_threshold(np.sort(Z @ u), float(u @ delta), pi1)[1]
    U = fibonacci(6000); U = U[U @ delta > 0]; Zs = Z0[:200000]
    e = np.array([value(u, Zs) for u in U]); u = U[np.argmin(e)]; best = value(u, Z0); step = 0.08
    for _ in range(8):                                   # local refinement on the full selection sample
        C = u + step * rng.standard_normal((150, 3)); C /= np.linalg.norm(C, axis=1, keepdims=True)
        ec = np.array([value(v, Z0) for v in C])
        if ec.min() <= best: u, best = C[np.argmin(ec)], ec.min()
        step /= 2
    c = best_threshold(np.sort(Z0 @ u), float(u @ delta), pi1)[0]
    return u, c, float(best)


def decompose_priors(name, equal=False, M=M, n_cov=400000):
    W = np.load(os.path.join(WORLDS, f"{name}.npz"))
    f = LogConcaveND.from_values(W["X"], W["logf"]); delta = W["delta"]
    pi1 = 0.5 if equal else float(W["pi1"]); l = np.log(pi1 / (1 - pi1))
    rng = np.random.default_rng(3)
    S = np.cov(f.sample(n_cov, rng).T); w = np.linalg.solve(S, delta); c_lda = float(w @ delta / 2 - l)
    g = np.random.default_rng(23); A0 = f.sample(M, g); T0 = f.sample(M, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = f.logpdf(T0 - delta) - f.logpdf(T0)
    bayes = float((1 - pi1) * np.mean(s > -l) + pi1 * np.mean(s > l))
    pw = np.sort(T0 @ w); mw = float(w @ delta)
    lda = float(risk(pw, mw, np.array([c_lda]), pi1)[0])
    c_w = best_threshold(np.sort(A0 @ w), mw, pi1)[0]          # best threshold for w, chosen on A0
    lda_thr = float(risk(pw, mw, np.array([c_w]), pi1)[0])
    u, c, sel = best_rule(A0, delta, pi1, g)
    lin = float(risk(np.sort(T0 @ u), float(u @ delta), np.array([c]), pi1)[0])
    wn = w / np.linalg.norm(w); ang = float(np.degrees(np.arccos(np.clip(abs(u @ wn), -1, 1))))
    return dict(dataset=name, pi1=pi1, bayes=bayes, lda=lda, lda_best_threshold=lda_thr, best_linear=lin,
                best_linear_selection=sel, excess=lda - bayes, threshold_error=lda - lda_thr,
                direction_error=lda_thr - lin, nonlinearity_error=lin - bayes, angle_deg=ang,
                c_lda=c_lda, c_best_w=c_w, u=u.tolist(), w=wn.tolist())


if __name__ == "__main__":
    from multiprocessing import Pool
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; equal = "--equal" in sys.argv
    names = args or DATASETS
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as P:
        res = P.starmap(decompose_priors, [(n, equal) for n in names])
    for r in res:
        print(f"{r['dataset']:26s} pi1 {r['pi1']:.3f}  Bayes {r['bayes']:.4f}  LDA {r['lda']:.4f}  excess {1e3*r['excess']:5.1f}"
              f"  threshold {1e3*r['threshold_error']:5.1f}  direction {1e3*r['direction_error']:5.1f}"
              f"  nonlinearity {1e3*r['nonlinearity_error']:5.1f}  angle {r['angle_deg']:4.1f}", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = "decomposition_equal_check.json" if equal else "decomposition_priors.json"
    json.dump(res, open(os.path.join(HERE, "results", out), "w"), indent=1)
