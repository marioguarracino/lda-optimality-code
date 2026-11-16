# Figure 2: the optimality of LDA depends on the direction of the shift (logistic slices)
import numpy as np
from scipy import stats
from figstyle import plt, C0, C1, INK, MUTED, AXC, clean
rng=np.random.default_rng(5)
k,th=3.0,0.6; sh=k*th                      # w = Gamma(3,0.6) - 1.8 (mean 0)
b=lambda w: 0.3*np.sqrt(1+0.3*w**2); a=0.6
def logf(u,w):
    lg=stats.gamma.logpdf(w+sh,k,scale=th)
    z=np.abs(u-a*w)/b(w)
    return lg-np.log(b(w))-z-2*np.log1p(np.exp(-z))
def samp(n):
    w=rng.gamma(k,th,n)-sh; u=a*w+rng.logistic(0,b(w)); return np.c_[u,w]
X0=samp(600000)
def errs(d):
    X1=X0+d; Z=np.vstack([X0,X1]); y=np.r_[np.zeros(len(X0)),np.ones(len(X0))]
    with np.errstate(divide="ignore",invalid="ignore"):
        s=logf(Z[:,0]-d[0],Z[:,1]-d[1])-logf(Z[:,0],Z[:,1])
    s=np.nan_to_num(s,nan=0.0); eb=np.mean((s>0)!=y)
    S=np.cov(X0.T); w=np.linalg.solve(S,d); el=np.mean(((Z-d/2)@w>0)!=y); return eb,el,w
def scale_for(v,target=0.10):
    lo,hi=0.2,8
    for _ in range(25):
        c=(lo+hi)/2; eb=errs(c*v)[0]; lo,hi=(c,hi) if eb>target else (lo,c)
    return c*v
dA=scale_for(np.array([1.,0.])); dB=scale_for(np.array([1.,1.])/np.sqrt(2))
eA=errs(dA); eB=errs(dB); print("A",dA,eA[:2],"B",dB,eB[:2])
g1=np.linspace(-4,6.5,421); g2=np.linspace(-2.6,5.5,341); U,W=np.meshgrid(g1,g2)
fig,axs=plt.subplots(1,2,figsize=(6.0,3.0),sharey=True)
lev=np.log([0.01,0.04,0.12])
def panel(ax,d,e,title):
    F0=logf(U,W); F1=logf(U-d[0],W-d[1]); m=F0.max()
    ax.contour(U,W,F0-m,levels=lev,colors=C0,linewidths=0.7,linestyles="solid"); ax.contour(U,W,F1-m,levels=lev,colors=C1,linewidths=0.8,linestyles="solid")
    with np.errstate(invalid="ignore"): D=np.where(np.maximum(F0,F1)-m>np.log(5e-4),F1-F0,np.nan)
    ax.contour(U,W,D,levels=[0],colors=INK,linewidths=1.5)
    w=e[2]; ax.contour(U,W,(U-d[0]/2)*w[0]+(W-d[1]/2)*w[1],levels=[0],colors=MUTED,linewidths=1.2,linestyles="--")
    ax.text(0.98,0.03,f"Bayes {e[0]:.3f}\nLDA {e[1]:.3f}",transform=ax.transAxes,va="bottom",ha="right",fontsize=7,color=INK)
    ax.set_title(title,fontsize=8.5,loc="left",color=INK); ax.set_xlabel(r"$u$"); ax.set_aspect("equal"); clean(ax)
panel(axs[0],dA,eA,r"(a) shift along $u$")
panel(axs[1],dB,eB,r"(b) oblique shift")
axs[0].set_ylabel(r"$w$")
from matplotlib.lines import Line2D
h=[Line2D([],[],color=INK,lw=1.5),Line2D([],[],color=MUTED,lw=1.2,ls="--"),Line2D([],[],color=C0,lw=0.8),Line2D([],[],color=C1,lw=0.9)]
fig.legend(h,["Bayes boundary","LDA","class 0","class 1"],loc="lower center",ncol=4,frameon=False,fontsize=7.5)
fig.tight_layout(rect=(0,0.09,1,1)); fig.savefig("figure2.pdf")
