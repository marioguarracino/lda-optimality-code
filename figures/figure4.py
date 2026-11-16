# Figure 4: direction error and nonlinearity error, N(0,1) x Laplace(0,1) classes, delta = (2,2)
import numpy as np
from scipy import stats, integrate
from figstyle import *
def R(theta,d):
    c,s=np.cos(theta),np.sin(theta); t=0.5*(c*d[0]+s*d[1])
    if t<0: t=-t
    c,s=abs(c),abs(s)
    if s<1e-12: return stats.norm.sf(t/c)
    if c<1e-12: return stats.laplace.sf(t/s)
    f=lambda l: stats.laplace.pdf(l)*stats.norm.sf((t-s*l)/c)
    return integrate.quad(f,-40,40,points=[0],limit=200)[0]
bayes={(1,2):0.1611,(2,2):0.0989}
fig,axs=plt.subplots(1,2,figsize=(6.4,3.0),gridspec_kw=dict(width_ratios=[0.8,1]),squeeze=False)
g1=np.linspace(-3,5,400); g2=np.linspace(-3.5,5.5,450); X1,X2=np.meshgrid(g1,g2)
dens=lambda a,b: stats.norm.pdf(a)*stats.laplace.pdf(b)
for row,d in enumerate([(2,2)]):
    th=np.radians(np.linspace(0,90,361)); r=np.array([R(t,d) for t in th])
    fis=np.degrees(np.arctan2(d[1]/2,d[0])); i=r.argmin(); best=np.degrees(th[i]); rf=R(np.radians(fis),d); rb=bayes[d]
    # left: geometry
    ax=axs[row,0]; lev=[0.01,0.04,0.1]
    ax.contour(X1,X2,dens(X1,X2),levels=lev,colors=C0,linewidths=0.7)
    ax.contour(X1,X2,dens(X1-d[0],X2-d[1]),levels=lev,colors=C1,linewidths=0.7)
    lo=d[0]*X1-d[0]**2/2+np.abs(X2)-np.abs(X2-d[1]); ax.contour(X1,X2,lo,levels=[0],colors=INK,linewidths=1.4)
    m=np.array(d)/2
    for ang,sty,col in [(fis,"--",MUTED),(best,":",INK)]:
        v=np.array([np.cos(np.radians(ang)),np.sin(np.radians(ang))]); ax.contour(X1,X2,(X1-m[0])*v[0]+(X2-m[1])*v[1],levels=[0],colors=col,linewidths=1.2,linestyles=sty)
    ax.set_aspect("equal"); ax.set_xlim(g1[0],g1[-1]); ax.set_ylim(g2[0],g2[-1]); ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$",labelpad=1)
    ax.set_title(rf"(a) $\delta=({d[0]},{d[1]})$",fontsize=8.5,loc="left",color=INK); clean(ax)
    # right: R(u)
    ax=axs[row,1]
    ax.plot(np.degrees(th),r,color=INK,lw=1.3)
    ax.axhline(rb,color=MUTED,lw=1,ls="--")
    ax.plot([fis],[rf],"o",color=C1,ms=5,zorder=3); ax.plot([best],[r[i]],"s",color=C0,ms=5,zorder=3)
    ax.hlines([r[i]],best,96,color=C0,lw=0.6,ls=":"); ax.hlines([rf],fis,96,color=C1,lw=0.6,ls=":")
    x0=95
    ax.annotate("",xy=(x0,rb),xytext=(x0,r[i]),arrowprops=dict(arrowstyle="<->",color=INK,lw=0.8,shrinkA=0,shrinkB=0))
    yn=(rb+r[i])/2 if r[i]-rb>0.004 else rb-0.0035
    ax.text(x0+1.5,yn,f"nonlinearity\nerror {r[i]-rb:.4f}",va="center",fontsize=7,color=INK)
    if rf-r[i]>0.0005:
        ax.annotate("",xy=(x0,r[i]),xytext=(x0,rf),arrowprops=dict(arrowstyle="<->",color=INK,lw=0.8,shrinkA=0,shrinkB=0))
        yd=(rf+r[i])/2 if rf-r[i]>0.004 else rf+0.0045
        ax.text(x0+1.5,yd,f"direction\nerror {rf-r[i]:.4f}",va="center",fontsize=7,color=INK)
    ax.set_ylim(rb-0.007,rb+0.03); ax.set_xlim(0,122); ax.set_xticks([0,15,30,45,60,75,90])
    ax.text(fis,rf+0.0012,rf"${fis:.1f}^\circ$",ha="center",fontsize=7,color=INK)
    ax.text(best,r[i]-0.0032,rf"${best:.1f}^\circ$",ha="center",fontsize=7,color=INK)
    ax.set_xlabel(r"angle of the direction $u$ (degrees)"); ax.set_ylabel("error")
    ax.set_title(r"(b) error of the midpoint rule along $u$",fontsize=8.5,loc="left",color=INK); clean(ax)
    print(d,"fisher",round(fis,2),round(rf,4),"best",round(best,2),round(r[i],4))
from matplotlib.lines import Line2D
h=[Line2D([],[],color=INK,lw=1.4),Line2D([],[],color=MUTED,lw=1.2,ls="--"),Line2D([],[],color=INK,lw=1.2,ls=":"),
   Line2D([],[],color=INK,lw=1.3,marker=None),Line2D([],[],color=C1,marker="o",ls="",ms=5),Line2D([],[],color=C0,marker="s",ls="",ms=5),Line2D([],[],color=MUTED,lw=1,ls="--")]
l=["Bayes boundary","LDA boundary","best linear boundary",r"$R(u)$","Fisher direction (LDA)","best direction","Bayes risk"]
fig.legend(h[:3]+h[4:6],l[:3]+l[4:6],loc="lower center",ncol=5,frameon=False,fontsize=7,handlelength=1.8,columnspacing=1)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig("figure4.pdf")
