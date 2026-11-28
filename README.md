# When is linear discriminant analysis Bayes-optimal? — code

Code and results for the paper *When is linear discriminant analysis Bayes-optimal? Exact conditions under location shifts*.
Every figure and every number of Section 5 can be reproduced from this repository.

## Installation

```
pip install -r requirements.txt
```

The results in the paper were computed with Python 3.13, NumPy 2.5, SciPy 1.18 and scikit-learn 1.9
(the power study with 500 replicates: see `experiments/power`).

## Contents

| Path | What it contains |
|---|---|
| `ldaopt/diagnostics.py` | Permutation test of a common shape (energy statistic, groups re-centred at every permutation), standardized energy statistic, test of ellipticity |
| `ldaopt/logconcave.py` | Log-concave maximum likelihood estimator in R^d (Cule, Samworth and Stewart, 2010), with exact sampling |
| `ldaopt/pmlb.py` | Selection and preparation of the PMLB data sets |
| `experiments/screening` | Section 5.3: tests and standardized statistics on the 20 PMLB data sets |
| `experiments/semisynthetic` | Section 5.3: estimated shapes, Table 1 and the extreme case |
| `experiments/power` | Section 5.2: power study of the two diagnostics |
| `figures` | One script per figure of the paper |
| `data` | PMLB metadata; the data sets are downloaded on first use |

## Reproducing the paper

| Paper | Command (from the folder named) | Time (2 cores) |
|---|---|---|
| Figures 1–6 | `figures/`: `python figureK.py`, K = 1, …, 6 | under 5 min each |
| Figure 7 and Section 5.2 | `experiments/power/`: run `power.ipynb`, then `figures/`: `python figure7.py` | 1–2 h on 8 cores |
| Section 5.3, screening | `experiments/screening/`: `python run_screening.py` | about 15 min |
| Section 5.3, shapes | `experiments/semisynthetic/`: `python build_worlds.py` | about 1 h per data set |
| Extreme case (`dis`, equal priors) | `experiments/semisynthetic/`: `python evaluate.py` | about 20 min |
| Table 1, equal priors: direction and nonlinearity error | `experiments/semisynthetic/`: `python decompose.py` | about 30 min |
| Table 1, observed priors: threshold, direction and nonlinearity error | `experiments/semisynthetic/`: `python decompose_priors.py` | about 9 min |
| Table 1, sample LDA | `experiments/semisynthetic/`: `python sample_lda.py` | about 10 min |

The estimated shapes used in the paper are included in `experiments/semisynthetic/worlds`, so the scripts
reproduce Table 1 without refitting them. All random seeds are fixed. The results of every experiment are
in the `results` folder next to its script.

## Data

The data sets are from the Penn Machine Learning Benchmarks (https://github.com/EpistasisLab/pmlb),
distributed under the MIT license. `data/pmlb_summary_stats.tsv` is the PMLB metadata file used to select the
candidates; the data files are downloaded into `data/` on first use.

## License

MIT; see `LICENSE`.
