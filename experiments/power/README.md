# Power study (Section 5.2, Figure 7)

`power.ipynb` is self-contained. Set `R` in the first cell (500 in the paper; 3 for a quick check) and run all
cells. Each cell of the design is saved in `results/` as soon as it is done, so an interrupted run resumes.
The results in `results/` were computed with Python 3.11, NumPy 1.26, SciPy 1.17 and scikit-learn 1.9 on a
laptop (`results/run_info.json`); their first 100 replicates coincide with those of an earlier run with the
same seeds under Python 3.13 and NumPy 2.5.
