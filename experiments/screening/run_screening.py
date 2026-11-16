"""Section 5.3: screening of the PMLB candidates.

For each candidate: the three selected variables, the permutation test of a common shape
(999 permutations), the test of ellipticity of the residuals (499 resamples) and the energy
statistic standardized by its permutation distribution (199 permutations).
Writes results/screening.json. About 15 minutes on two cores."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np
from joblib import Parallel, delayed
from ldaopt import candidates, prepare, energy_shift_test, ellipticity_test, energy_z, residuals


def screen(name):
    D = prepare(name)
    if D is None: return dict(dataset=name, skip="fewer than three continuous variables")
    X, y = D["X"], D["y"]
    return dict(dataset=name, n=int(len(y)), minority=int(min(y.sum(), (1 - y).sum())), vars=D["vars"], logs=D["logs"],
                p_shift=float(energy_shift_test(X, y, B=999)[1]),
                p_ellip=float(ellipticity_test(residuals(X, y), B=499)[1]),
                z=energy_z(X, y, B=199))


if __name__ == "__main__":
    res = Parallel(n_jobs=int(os.environ.get("N_JOBS", 2)))(delayed(screen)(n) for n in candidates())
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "screening.json"), "w"), indent=1)
    ok = sorted([r for r in res if "skip" not in r], key=lambda r: r["z"])
    print(f"{len(ok)} data sets screened; {len(res) - len(ok)} skipped")
    for r in ok:
        print(f"{r['dataset']:36s} n={r['n']:5d} p_shift={r['p_shift']:.3f} p_ellip={r['p_ellip']:.3f} z={r['z']:6.1f}")
