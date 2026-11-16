"""Data sets of the Penn Machine Learning Benchmarks used in Section 5.3."""
import os, urllib.request
import numpy as np, pandas as pd
from scipy.stats import skew, ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
URLS = ["https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz",
        "https://github.com/EpistasisLab/pmlb/raw/master/datasets/{0}/{0}.tsv.gz"]
SYNTHETIC = {"Hill_Valley_with_noise", "Hill_Valley_without_noise", "ring", "twonorm"}


def candidates():
    """Binary classification data sets with at least 300 observations and three continuous
    variables (PMLB metadata), excluding deprecated duplicates and synthetic data."""
    d = pd.read_csv(os.path.join(DATA, "pmlb_summary_stats.tsv"), sep="\t")
    c = d[(d.task == "classification") & (d.n_classes == 2) & (d.n_instances >= 300)
          & (d.n_continuous_features >= 3)]
    return sorted(n for n in c.dataset if not n.startswith("_deprecated_") and n not in SYNTHETIC)


def fetch(name):
    f = os.path.join(DATA, f"{name}.tsv.gz")
    if not os.path.exists(f) or os.path.getsize(f) < 100:
        for u in URLS:
            try:
                urllib.request.urlretrieve(u.format(name), f)
                if os.path.getsize(f) > 100: break
            except Exception:
                pass
    return f


def prepare(name, cap=1000, seed=0):
    """Three continuous variables with the largest Welch statistic; a variable counts as
    continuous if it takes at least 20 distinct values, and a positive variable with skewness
    above 1 is log-transformed; at most `cap` observations, subsampled stratified by class.
    Returns None if fewer than three variables are continuous."""
    d = pd.read_csv(fetch(name), sep="\t"); d = d[d.target.notna()]; y = d.pop("target").values
    labs = np.unique(y); y = (y == labs[1]).astype(int)
    cont = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() >= 20]
    if len(cont) < 3: return None
    X = d[cont].astype(float).copy(); logs = []
    for c in cont:
        if X[c].min() > 0 and skew(X[c].dropna()) > 1: X[c] = np.log(X[c]); logs.append(c)
    t = {c: abs(ttest_ind(X[c][y == 1], X[c][y == 0], equal_var=False, nan_policy='omit').statistic) for c in cont}
    sel = sorted(t, key=t.get, reverse=True)[:3]
    ok = X[sel].notna().all(1).values; X = X[sel].values[ok]; y = y[ok]; idx = np.arange(len(y))
    if len(y) > cap:
        rng = np.random.default_rng(seed)
        idx = np.concatenate([rng.choice(np.where(y == k)[0], int(round(cap * np.mean(y == k))), replace=False) for k in (0, 1)]); idx.sort()
    return dict(X=X[idx], y=y[idx], vars=sel, logs=[c for c in sel if c in logs], n_full=len(y), n_cont=len(cont))
