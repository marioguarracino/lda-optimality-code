"""Section 5.3, Table 1: mean error of sample LDA over ten training samples of the original size.

The errors are evaluated on the same 10^6 points of class 0 as in decompose_priors.py (observed priors)
and decompose.py (equal priors), with the formula for R(u, c) of decompose_priors.py; with equal priors
LDA is fitted with the priors set to 1/2. Writes results/sample_lda_priors.json and
results/sample_lda_equal.json."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
WORLDS = os.environ.get("WORLDS_DIR", os.path.join(HERE, "worlds"))
import numpy as np
from multiprocessing import Pool
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from ldaopt import LogConcaveND
import decompose_priors as d


def sample_lda(name, equal=False, reps=10):
    W = np.load(os.path.join(WORLDS, f"{name}.npz"))
    f = LogConcaveND.from_values(W["X"], W["logf"]); delta = W["delta"]
    pi1 = 0.5 if equal else float(W["pi1"]); n0, n1 = int(W["n0"]), int(W["n1"])
    g = np.random.default_rng(21 if equal else 23); f.sample(d.M, g); T0 = f.sample(d.M, g)
    errs = []
    for r in range(reps):
        h = np.random.default_rng(100 + r)
        X = np.vstack([f.sample(n0, h), f.sample(n1, h) + delta]); y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
        L = LinearDiscriminantAnalysis(priors=[0.5, 0.5] if equal else None).fit(X, y)
        u = L.coef_[0]; c = -L.intercept_[0]
        errs.append(float(d.risk(np.sort(T0 @ u), float(u @ delta), np.array([c]), pi1)[0]))
    return name, float(np.mean(errs)), float(np.std(errs))


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as P:
        obs = P.starmap(sample_lda, [(n, False) for n in d.DATASETS])
        eq = P.starmap(sample_lda, [(n, True) for n in d.DATASETS[:5]])
    json.dump(obs, open(os.path.join(HERE, "results", "sample_lda_priors.json"), "w"), indent=1)
    json.dump([r[:2] for r in eq], open(os.path.join(HERE, "results", "sample_lda_equal.json"), "w"), indent=1)
    for n, m, s in obs: print(f"{n:26s} observed priors {m:.4f}")
    for n, m, s in eq: print(f"{n:26s} equal priors    {m:.4f}")
