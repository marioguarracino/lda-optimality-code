# Figure 1: (a) elliptical shape, LDA = Bayes; (b) non-elliptical shape, LDA differs from Bayes
import json
import numpy as np
from figstyle import plt, C0, C1, INK, MUTED, clean
from matplotlib.lines import Line2D
L = np.array([[1.0, 0.0], [0.5, 1.0]]); Li = np.linalg.inv(L)
rng = np.random.default_rng(3)
def nq(Z, q): return (np.abs(Z) ** q).sum(-1) ** (1 / q)
def samp(q, n):
    """Shape exp(-||L^{-1}x||_q), q = 1 or 2: radius Gamma(2,1), direction from the cone measure."""
    R = rng.gamma(2, 1.0, n); U = rng.standard_normal((n, 2)) if q == 2 else rng.laplace(size=(n, 2))
    U /= nq(U, q)[:, None]; return (R[:, None] * U) @ L.T
cases = {2: np.array([3.64, 0.]), 1: np.array([2.86, 0.])}      # shifts giving Bayes error 0.10
g1 = np.linspace(-4.5, 7, 461); g2 = np.linspace(-4.5, 4.5, 361); X1, X2 = np.meshgrid(g1, g2); G = np.stack([X1, X2], -1)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.1), sharey=True)
plt.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.24, wspace=0.06)
def base(ax, q, d):
    lev = [0.06, 0.2, 0.5]
    ax.contour(X1, X2, np.exp(-nq(G @ Li.T, q)), levels=lev, colors=C0, linewidths=0.7)
    ax.contour(X1, X2, np.exp(-nq((G - d) @ Li.T, q)), levels=lev, colors=C1, linewidths=0.8)
    ax.contour(X1, X2, nq(G @ Li.T, q) - nq((G - d) @ Li.T, q), levels=[0], colors=INK, linewidths=1.6)
    X0 = samp(q, 400000); S = np.cov(X0.T); w = np.linalg.solve(S, d)
    ax.contour(X1, X2, G @ w - w @ d / 2, levels=[0], colors=MUTED, linewidths=1.2, linestyles="--")
    eb = np.mean(nq(X0 @ Li.T, q) > nq((X0 - d) @ Li.T, q)); el = np.mean(X0 @ w > w @ d / 2)
    ax.set_aspect("equal"); ax.set_xlim(g1[0], g1[-1]); ax.set_ylim(g2[0], g2[-1]); clean(ax)
    ax.set_xticks([-4, -2, 0, 2, 4, 6]); ax.set_xlabel(r"$x_1$"); return dict(bayes=eb, lda=el)
out = {"a": base(axs[0], 2, cases[2]), "b": base(axs[1], 1, cases[1])}
axs[0].set_title("(a) elliptical shape", loc="left", fontsize=8.5, color=INK); axs[0].set_ylabel(r"$x_2$", labelpad=1)
axs[1].set_title("(b) non-elliptical shape", loc="left", fontsize=8.5, color=INK)
h = [Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=MUTED, lw=1.2, ls="--"), Line2D([], [], color=C0, lw=0.8), Line2D([], [], color=C1, lw=0.9)]
fig.legend(h, ["Bayes boundary", "population LDA", "class 0", "class 1"], loc="lower center", ncol=4, frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.1)
fig.savefig("figure1.pdf"); print(json.dumps(out, default=float))
