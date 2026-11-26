import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda s: C.append(nbf.v4.new_markdown_cell(s)); code=lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# Realistic shapes (paper 1, Section 5.3): selection by $H_c$, worlds, errors

Run from the folder `experiments/semisynthetic` of the bundle (it contains `ldaopt`, the PMLB files and the worlds already fitted).

1. **Screening** of the 20 PMLB candidates: size, minority class, permutation test of a common shape (999 permutations), coefficient of inhomogeneity $H_c$ (bias-corrected, size-free), test of ellipticity (499 resamples).
2. **Selection** (fixed before the results): all candidates with $H_c < 0.01$.
3. **Worlds**: fits the log-concave shape for every selected data set that has no world yet (about one hour each, in parallel).
4. **Errors**: observed priors (Bayes, population LDA, sample LDA) and equal priors (Bayes, excess, direction and nonlinearity error).
5. **Tables** in LaTeX, and `worlds_results.zip` to send back.

Every step saves its results and is skipped if they exist, so an interrupted run resumes. Set `QUICK = True` for a check of a few minutes (tiny settings; results are not usable).""")
code("""import os, sys, json, time, glob, zipfile, platform
HERE = os.path.abspath("."); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np, scipy, sklearn
from joblib import Parallel, delayed
QUICK = False
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
RES = os.path.join(HERE, "results_quick" if QUICK else "results"); os.makedirs(RES, exist_ok=True)
if QUICK:   # tiny run in a separate folder, so that the real worlds are not touched
    os.environ["WORLDS_DIR"] = os.path.join(HERE, "worlds_quick"); os.makedirs(os.environ["WORLDS_DIR"], exist_ok=True)
WORLDS = os.environ.get("WORLDS_DIR", os.path.join(HERE, "worlds"))
print(platform.platform(), "| Python", sys.version.split()[0], "| NumPy", np.__version__, "| SciPy", scipy.__version__,
      "| scikit-learn", sklearn.__version__, "| cores:", N_JOBS, "| QUICK:", QUICK)""")
md("## 1. Screening of the candidates")
code("""from ldaopt import candidates, prepare, energy_homogeneity, ellipticity_test, residuals
B_SHIFT, B_ELL = (49, 19) if QUICK else (999, 499)
def screen(name):
    D = prepare(name)
    if D is None: return dict(dataset=name, skip="fewer than three continuous variables")
    X, y = D["X"], D["y"]; T, p, Hc = energy_homogeneity(X, y, B=B_SHIFT)
    return dict(dataset=name, n=int(len(y)), minority=int(min(y.sum(), (1 - y).sum())), vars=D["vars"], logs=D["logs"],
                T=T, p_shift=p, H_c=Hc, p_ellip=float(ellipticity_test(residuals(X, y), B=B_ELL)[1]))
fn = os.path.join(RES, "screening_hc.json")
if not os.path.exists(fn):
    t = time.time(); scr = Parallel(n_jobs=N_JOBS)(delayed(screen)(n) for n in candidates())
    json.dump(scr, open(fn, "w"), indent=1); print(f"screening: {time.time()-t:.0f} s")
scr = json.load(open(fn)); ok = sorted([r for r in scr if "skip" not in r], key=lambda r: r["H_c"])
print(f"{len(ok)} screened, {len(scr)-len(ok)} skipped")
for r in ok:
    print(f"{r['dataset']:36s} n={r['n']:5d} min={r['minority']:4d} ({100*r['minority']/r['n']:4.1f}%)  "
          f"H_c={1e3*r['H_c']:6.1f}e-3  p_shift={r['p_shift']:.3f}  p_ellip={r['p_ellip']:.3f}")""")
md("## 2. Selection (rule fixed before the results)")
code("""H_MAX = 0.01
close = [r["dataset"] for r in ok if r["H_c"] < H_MAX]
selected = close
print("selected (H_c < 0.01):", selected)""")
md("## 3. Worlds (log-concave shapes); existing ones are reused")
code("""import build_worlds
missing = [n for n in selected if not os.path.exists(os.path.join(WORLDS, f"{n}.npz"))]
print("to fit:", missing)
if missing:
    t = time.time()
    done = Parallel(n_jobs=min(N_JOBS, len(missing)))(delayed(build_worlds.fit_world)(n, 60 if QUICK else 3000) for n in missing)
    for n, s in done: print(f"{n}: {s/60:.0f} min")
    print(f"worlds: {(time.time()-t)/60:.0f} min")""")
md("## 4. Errors with observed and equal priors")
code("""import evaluate, decompose
kw_e = dict(reps=2, n_obs=4000, n_eq=10000, n_cov=20000) if QUICK else {}
kw_d = dict(M=20000, n_eq=10000, n_cov=40000) if QUICK else {}
def run(n):
    f = os.path.join(RES, f"world_{n}.json")
    if os.path.exists(f): return json.load(open(f))
    r = dict(evaluate.evaluate(n, **kw_e)); d = decompose.decompose(n, **kw_d)
    r.update({k: d[k] for k in ["best_linear", "best_linear_selection", "direction_error", "nonlinearity_error", "angle_deg"]})
    r.update(bayes_equal_1e6=d["bayes"], lda_equal_1e6=d["lda"]); json.dump(r, open(f, "w"), indent=1); return r
t = time.time(); W = {r["dataset"]: r for r in Parallel(n_jobs=min(N_JOBS, len(selected)))(delayed(run)(n) for n in selected)}
print(f"errors: {(time.time()-t)/60:.0f} min")""")
md("## 5. Tables")
code("""short = {"credit_approval_germany": "credit-g", "horse_colic_surgery": "horse-colic",
         "breast_cancer_wisconsin_diagnostic": "breast-cancer", "heart_disease_cleveland": "heart-c",
         "credit_approval_australia": "credit-a"}
nm = lambda n: short.get(n, n)
Hc = {r["dataset"]: r["H_c"] for r in ok}
L = ["% Table A: the candidates, in increasing order of H_c; the data sets above the line are used", r"\\begin{tabular}{lrrr}", r"\\toprule",
     r"Data set & $n$ & Minority (\\%) & $H_c\\times10^{3}$\\\\", r"\\midrule"]
for k, r in enumerate(ok):
    if k == len(close): L.append(r"\\midrule")
    L.append(rf"\\texttt{{{nm(r['dataset'])}}} & {r['n']} & {100*r['minority']/r['n']:.1f} & {1e3*r['H_c']:.1f}\\\\")
L += [r"\\bottomrule", r"\\end{tabular}", "", "% Table B: errors and excess risks (x 1e-3), decreasing H_c", r"\\begin{tabular}{lccccccccc}", r"\\toprule",
      r" & \\multicolumn{4}{c}{Observed priors} & & \\multicolumn{4}{c}{Equal priors}\\\\", r"\\cmidrule{2-5}\\cmidrule{7-10}",
      r"Data set & Bayes & LDA$_\\infty$ & LDA & Excess & & Bayes & Excess & Dir. & Nonlin.\\\\", r"\\midrule"]
for n in sorted(close, key=lambda n: -Hc[n]):
    w = W[n]
    L.append(rf"\\texttt{{{nm(n)}}} & {w['bayes']:.3f} & {w['lda_inf']:.3f} & {w['lda_sample']:.3f} & {1e3*w['excess']:.1f} & & "
             rf"{w['bayes_equal_1e6']:.3f} & {1e3*(w['lda_equal_1e6']-w['bayes_equal_1e6']):.1f} & {1e3*w['direction_error']:.1f} & {1e3*w['nonlinearity_error']:.1f}\\\\")
L += [r"\\bottomrule", r"\\end{tabular}"]
print("largest p-value of the test of a common shape:", max(r["p_shift"] for r in ok),
      "| largest p-value of the ellipticity test among the selected:", max(r["p_ellip"] for r in ok if r["dataset"] in close))
open(os.path.join(RES, "tables.tex"), "w").write("\\n".join(L)); print("\\n".join(L))""")
md("## 6. Package the results")
code("""info = dict(platform=platform.platform(), python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
            sklearn=sklearn.__version__, cores=N_JOBS, quick=QUICK, selected=selected)
json.dump(info, open(os.path.join(RES, "run_info.json"), "w"), indent=1)
zname = "worlds_results_quick.zip" if QUICK else "worlds_results.zip"
with zipfile.ZipFile(zname, "w") as z:
    for f in glob.glob(os.path.join(RES, "*")): z.write(f, os.path.relpath(f, HERE))
    for n in selected: z.write(os.path.join(WORLDS, f"{n}.npz"), os.path.join("worlds", f"{n}.npz"))
print("-> send", zname)""")
nb["cells"]=C; nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"worlds.ipynb"); print("ok")
