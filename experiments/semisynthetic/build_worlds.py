"""Section 5.3: estimate the true shapes.

For each data set: the selected variables are standardized, the centred residuals of both
classes are pooled together with their reflections, and the log-concave maximum likelihood
estimator is fitted (L-BFGS-B, 3000 iterations). The fitted shape (data points and log-density
values), the observed shift and the observed priors are saved in worlds/<name>.npz.
The worlds used in the paper are included; rerunning takes about one hour per data set."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np
from ldaopt import prepare, LogConcaveND

DATASETS = ["credit_approval_germany", "profb", "bupa", "horse_colic_surgery", "dis", "hypothyroid"]

if __name__ == "__main__":
    for name in sys.argv[1:] or DATASETS:
        D = prepare(name); X, y = D["X"], D["y"]; X = (X - X.mean(0)) / X.std(0)
        m = [X[y == k].mean(0) for k in (0, 1)]
        R = np.vstack([X[y == k] - m[k] for k in (0, 1)]); R = np.vstack([R, -R])
        f = LogConcaveND().fit(R, 3000)
        np.savez(os.path.join(HERE, "worlds", f"{name}.npz"), X=f.X, logf=f.y, delta=m[1] - m[0],
                 pi1=y.mean(), n0=int((y == 0).sum()), n1=int(y.sum()))
        print(name, "fitted in", round(f.time), "s", flush=True)
