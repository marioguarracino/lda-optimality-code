# Figure 6: Laplace slices with a quadratic centre
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from figstyle import *
rng=np.random.default_rng(4); d=1.5; N=1_000_000
scale=lambda w: 0.5*(1+0.5*np.abs(w))
def sample(n,k,c):
    w=rng.standard_normal(n); u=c(w)+rng.laplace(0,scale(w))+k*d; return np.c_[w,u]
cases=[("quadratic",lambda w:0.7*w+0.4*w**2)]
fig,AX=plt.subplots(1,2,figsize=(6.0,3.0),sharey=True)
uu=np.linspace(-3,7,800); W0=[-2.1,-0.7,0.7,2.1]
for j,(name,c) in enumerate(cases):
    ax=AX[2*j]
    for w0 in W0:
        for k,col,al in [(0,C0,0.12),(1,C1,0.3)]:
            mu=c(w0)+k*d; b=scale(w0); p=np.exp(-np.abs(uu-mu)/b)/(2*b)
            ax.plot(w0+0.6*p,uu,color=col,lw=0.8)
        ax.axvline(w0,color=AXC,lw=0.4)
    ww=np.linspace(-3,3,200); ax.plot(ww,c(ww)+d/2,color=INK,lw=1.3)
    ax.set_xlim(-3,3); ax.set_xlabel(r"$w$"); ax.set_title("(a) slices",fontsize=8,loc="left",color=INK); clean(ax)
    ax=AX[2*j+1]
    X=np.r_[sample(N,0,c),sample(N,1,c)]; y=np.r_[np.zeros(N),np.ones(N)]
    L=LDA().fit(X,y); T=np.r_[sample(N,0,c),sample(N,1,c)]
    eL=np.mean(L.predict(T)!=y); eB=np.mean(((T[:,1]-c(T[:,0]))>d/2)!=y); print(name,"LDA",round(eL,4),"Bayes",round(eB,4))
    S0=sample(250,0,c); S1=sample(250,1,c)
    ax.scatter(S0[:,0],S0[:,1],s=3.5,color=C0,alpha=0.7,lw=0,marker="o"); ax.scatter(S1[:,0],S1[:,1],s=5,color=C1,alpha=0.9,lw=0,marker="^")
    ax.plot(ww,c(ww)+d/2,color=INK,lw=1.4)
    a,b0=L.coef_[0],L.intercept_[0]; ax.plot(ww,-(a[0]*ww+b0)/a[1],color=MUTED,lw=1.2,ls="--")
    ax.text(0.04,0.97,f"Bayes {eB:.3f}\nLDA {eL:.3f}",transform=ax.transAxes,va="top",fontsize=7,color=INK)
    ax.set_xlim(-3,3); ax.set_xlabel(r"$w$"); ax.set_title("(b) samples",fontsize=8,loc="left",color=INK); clean(ax)
AX[0].set_ylim(-3,6.5); AX[0].set_ylabel(r"$u$ (shift direction)")
from matplotlib.lines import Line2D
h=[Line2D([],[],color=INK,lw=1.4),Line2D([],[],color=MUTED,lw=1.2,ls="--"),Line2D([],[],color=C0,marker="o",ls="",ms=3.5),Line2D([],[],color=C1,marker="^",ls="",ms=4)]
fig.legend(h,["Bayes boundary","LDA","class 0","class 1"],loc="lower center",ncol=4,frameon=False,fontsize=7.5)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig("figure6.pdf")
