import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# grayscale palette: figures print in black and white
C0,C1="#2e2e2e","#a6a6a6"; INK="#1a1a1a"; MUTED="#5a5a5a"; AXC="#8a8a84"
plt.rcParams.update({"font.size":8,"axes.edgecolor":AXC,"axes.labelcolor":INK,"xtick.color":AXC,
    "ytick.color":AXC,"axes.linewidth":0.6,"pdf.fonttype":42,"mathtext.fontset":"cm",
    "font.family":"serif","font.serif":["DejaVu Serif"]})
def clean(ax,left=True):
    for s in ("top","right"): ax.spines[s].set_visible(False)
    if not left: ax.spines["left"].set_visible(False); ax.set_yticks([])
