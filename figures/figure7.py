# Figure 7: rejection rate of the two diagnostics against the population excess risk of LDA (p = 3).
# Reads experiments/power/results, written by experiments/power/power.ipynb (largest R available).
import os, re, glob, json
import numpy as np, pandas as pd
from figstyle import *
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "power", "results")
R = max(int(re.search(r"_R(\d+)\.json", f).group(1)) for f in glob.glob(os.path.join(P, "*_R*.json")))
df = pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(os.path.join(P, f"*_R{R}.json"))])
ex = json.load(open(os.path.join(P, "excess.json")))
def er(f, th):
    k = [k for k in ex if k.rsplit("_", 1)[0] == f and abs(float(k.rsplit("_", 1)[1]) - th) < 1e-9][0]
    b, l = ex[k]; return max((l - b) * 1e3, 0)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
sty = {100: ":", 200: "--", 500: "-"}; out = {}
for ax, (f, col, title) in zip(axs, [("shift", "p_shift", "(a) common shape: class 1 scaled by $1+\\theta$"),
                                     ("ellip", "p_ellip", r"(b) ellipticity: shape $\exp(-\|L^{-1}x\|_q)$")]):
    for n in [100, 200, 500]:
        g = (df[(df.fam == f) & (df.n == n)].groupby("th")[col].apply(lambda p: np.mean(p < 0.05)))
        x = [er(f, t) for t in g.index]
        ax.plot(x, g.values, color=INK, ls=sty[n], lw=1.3, marker="o", ms=3, label=f"$n={n}$ per class")
        out[f"{f}_{n}"] = list(zip(np.round(x, 2), g.values.round(3)))
    ax.axhline(0.05, color=AXC, lw=0.8); ax.set_ylim(0, 1.02); ax.set_xlabel(r"population excess risk of LDA ($\times10^{-3}$)")
    ax.set_title(title, fontsize=8.5, loc="left", color=INK); clean(ax)
axs[0].set_ylabel("rejection rate at level 0.05")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figure7.pdf")
t5 = df[df.fam == "t5"].groupby("n")[["p_shift", "p_ellip"]].apply(lambda d: (d < 0.05).mean().round(3).to_dict())
print(json.dumps(dict(R=R, curves=out, t5_null=t5.to_dict()), default=float))
