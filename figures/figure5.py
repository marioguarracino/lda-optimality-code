# Figure 5: elliptical shape with a non-monotone generator, f(x) proportional to |x|^2 exp(-|x|^2)
import numpy as np
from scipy import stats, integrate
from figstyle import *
d=np.array([1.2,0.0])
f=lambda X1,X2: (X1**2+X2**2)*np.exp(-(X1**2+X2**2))/np.pi
g=np.linspace(-3,4.2,700); X1,X2=np.meshgrid(g,g-0.6); dA=(g[1]-g[0])**2
F0=f(X1,X2); F1=f(X1-d[0],X2-d[1]); D=F1-F0
bayes=0.5*np.sum(np.minimum(F0,F1))*dA
lda=0.5*(np.sum(F0[X1>d[0]/2])+np.sum(F1[X1<=d[0]/2]))*dA
print("Bayes",round(bayes,4),"LDA",round(lda,4))
fig,axs=plt.subplots(1,2,figsize=(6.4,3.0),gridspec_kw=dict(width_ratios=[1.15,1]))
ax=axs[0]
lev=[0.05,0.1,0.15]
ax.contour(X1,X2,F0,levels=lev,colors=C0,linewidths=0.8); ax.contour(X1,X2,F1,levels=lev,colors=C1,linewidths=0.9)
ax.contour(X1,X2,D,levels=[0],colors=INK,linewidths=1.4)
ax.axvline(d[0]/2,color=MUTED,lw=1.3,ls="--")
ax.plot([],[],color=INK,lw=1.4,label="Bayes boundary"); ax.plot([],[],color=MUTED,lw=1.3,ls="--",label="LDA")
ax.plot(0,0,"o",color=C0,ms=4); ax.plot(*d,"o",color=C1,ms=4)
ax.set_aspect("equal"); ax.set_xlim(-2.6,3.8); ax.set_ylim(-2.8,2.8)
ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$",labelpad=1)
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.17),ncol=2,frameon=False,fontsize=7,handlelength=1.8,columnspacing=0.8)
ax.set_title(rf"(a) $f\propto\|x\|^2e^{{-\|x\|^2}}$, $\delta=(1.2,0)$",fontsize=8.5,loc="left",color=INK); clean(ax)
ax=axs[1]
t=np.linspace(-3.5,4.5,800); p=(t**2+0.5)*np.exp(-t**2)/np.sqrt(np.pi); p1=((t-d[0])**2+0.5)*np.exp(-(t-d[0])**2)/np.sqrt(np.pi)
ax.plot(t,p,color=C0,lw=1.1,label="class 0")
ax.plot(t,p1,color=C1,lw=1.1,label="class 1")
ax.axvline(d[0]/2,color=MUTED,lw=1.1,ls="--",label="midpoint (1D LDA)")
cross=t[1:][np.diff(np.sign(p1-p))!=0]
for c in cross: ax.axvline(c,color=INK,lw=0.8,ls=":")
ax.plot([],[],color=INK,lw=0.8,ls=":",label="Bayes thresholds")
ax.set_xlim(-3.5,4.5); ax.set_ylim(0,None); ax.set_xlabel(r"$x_1$")
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.17),ncol=2,frameon=False,fontsize=7,handlelength=1.8)
ax.set_title(r"(b) projection on $x_1$: bimodal",fontsize=8.5,loc="left",color=INK); clean(ax,left=False)
print("Bayes thresholds 1D",np.round(cross,3))
fig.tight_layout(); fig.savefig("figure5.pdf")
