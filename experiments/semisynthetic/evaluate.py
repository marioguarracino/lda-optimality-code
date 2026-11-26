"""Section 5.3, Table 2 and the extreme case: excess risk of LDA on the estimated shapes.

Observed priors: Bayes error and error of population LDA on 40 000 test points, and mean error
of LDA fitted to ten samples of the original size. Equal priors: Bayes error and excess risk of
population LDA on 10^5 test points per class, with paired standard errors. Also reports the
share of test points outside the support of one of the two shifted shapes.
Writes results/semisynthetic.json. About 20 minutes on one core."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
WORLDS = os.environ.get("WORLDS_DIR", os.path.join(HERE, "worlds"))
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from ldaopt import LogConcaveND
from build_worlds import DATASETS


def lda_rule(f, delta, rng, M, lp=0.0):
    S = np.cov(f.sample(M, rng).T); w = np.linalg.solve(S, delta)
    return lambda Z: (Z @ w > w @ delta / 2 - lp).astype(int)


def score(f, Z, delta):
    with np.errstate(invalid="ignore", divide="ignore"):
        return f.logpdf(Z - delta) - f.logpdf(Z)


def evaluate(name, reps=10, n_obs=40000, n_eq=100000, n_cov=200000):
    W = np.load(os.path.join(WORLDS, f"{name}.npz"))
    f = LogConcaveND.from_values(W["X"], W["logf"]); delta = W["delta"]; pi1 = float(W["pi1"])
    n0, n1 = int(W["n0"]), int(W["n1"]); out = dict(dataset=name, n=n0 + n1, minority=min(n0, n1))
    # observed priors
    rng = np.random.default_rng(1); N = n_obs; m1 = rng.binomial(N, pi1)
    Zt = np.vstack([f.sample(N - m1, rng), f.sample(m1, rng) + delta]); yt = np.r_[np.zeros(N - m1, int), np.ones(m1, int)]
    lp = np.log(pi1 / (1 - pi1))
    out["bayes"] = float(np.mean(((score(f, Zt, delta) + lp) > 0) != yt))
    out["lda_inf"] = float(np.mean(lda_rule(f, delta, rng, n_cov, lp)(Zt) != yt))
    errs = []
    for r in range(reps):
        g = np.random.default_rng(100 + r)
        X = np.vstack([f.sample(n0, g), f.sample(n1, g) + delta]); y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
        errs.append(float(np.mean(LinearDiscriminantAnalysis().fit(X, y).predict(Zt) != yt)))
    out["lda_sample"] = float(np.mean(errs)); out["excess"] = out["lda_inf"] - out["bayes"]
    # equal priors
    rng = np.random.default_rng(7); N = n_eq
    Zt = np.vstack([f.sample(N, rng), f.sample(N, rng) + delta]); yt = np.r_[np.zeros(N, int), np.ones(N, int)]
    s = score(f, Zt, delta); eb = ((s > 0) != yt).astype(float)
    el = (lda_rule(f, delta, rng, 2 * n_cov)(Zt) != yt).astype(float); d = el - eb
    out.update(bayes_equal=float(eb.mean()), excess_equal=float(d.mean()), se_equal=float(d.std() / np.sqrt(len(d))),
               outside_support=float(np.mean(~np.isfinite(s))), excess_from_outside=float(np.mean(d * ~np.isfinite(s))))
    return out


if __name__ == "__main__":
    res = [evaluate(n) for n in (sys.argv[1:] or DATASETS)]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "semisynthetic.json"), "w"), indent=1)
    print(f"{'data set':26s}{'n':>6s}{'min':>5s}{'Bayes':>8s}{'LDAinf':>8s}{'LDA':>8s}{'exc':>6s} |{'Bayes':>7s}{'exc':>6s}  (excess x1e-3)")
    for r in res:
        print(f"{r['dataset']:26s}{r['n']:6d}{r['minority']:5d}{r['bayes']:8.3f}{r['lda_inf']:8.3f}{r['lda_sample']:8.3f}"
              f"{1e3*r['excess']:6.1f} |{r['bayes_equal']:7.3f}{1e3*r['excess_equal']:6.1f}")
