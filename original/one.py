# Figure 1 (interaction) and the seed-by-seed figure. usage: one.py RESDIR OUTDIR CONTROLDIR FULLDIR
import json,sys,numpy as np,matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
from scipy import stats
R,O=sys.argv[1:3]; S=list(range(401,417)); BL,OR,INK,GD="#257de0","#f47230","#191919","#e4e4e4"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"stix","font.size":9.5,"axes.edgecolor":"#999999","axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"text.color":INK,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
Y=lambda g,a:np.array([100*json.load(open(f"{R}/{g}_{a}_{s}.json"))["acc"]["40"] for s in S])
ci=lambda x:(x.mean(),stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5)
C=sys.argv[3]; Z=lambda a:np.array([100*json.load(open(f"{C}/hybrid_{a}_{s}.json"))["acc"]["40"] for s in S])
g1,g0,gc=Y("adapter","r24")-Y("adapter","dr"),Y("merged","r24")-Y("merged","dr"),Z("r24")-Z("dr")
W=lambda a:np.array([100*json.load(open(f"{sys.argv[4]}/full_{a}_{s}.json"))["acc"]["40"] for s in S]); gf=W("r24")-W("dr")
f,(a,b)=plt.subplots(1,2,figsize=(5.5,2.9),gridspec_kw=dict(width_ratios=[1,1.35],wspace=.12))
for r,c,n in(("r24",OR,"BAS-GRPO"),("dr",BL,"Dr.GRPO")):
    v=[Y("merged",r).mean(),Y("adapter",r).mean()]; a.plot([0,1],v,color=c,lw=2.2,marker="o",ms=7,mec="white",mew=1.2); a.text(1.07,v[1],f"{n}\n{v[1]:.1f}",va="center",fontsize=9); a.text(-.07,v[0]+(1.3 if r=="dr" else -1.3),f"{v[0]:.1f}",va="center",ha="right",fontsize=9)
a.set_xticks([0,1],["matched\n$g_0$","mismatched\n$g_1$"]); a.set_xlim(-.35,1.75); a.spines["bottom"].set_bounds(-.1,1.1); a.set_ylim(30,62); a.set_ylabel("Held-out accuracy (%)"); a.grid(axis="y",color=GD,lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
for y,(n,v,fill,w) in enumerate((("DTB, control $g_{\\mathrm{f}}$",g1-gf,False,"normal"),("DTB, control $g_{\\mathrm{c}}$",g1-gc,False,"normal"),("Differential trainer bias (DTB)",g1-g0,True,"bold"),("Lead of BAS-GRPO, matched $g_0$",g0,False,"normal"),("Lead of BAS-GRPO, mismatched $g_1$",g1,True,"normal"))):
    m,h=ci(v); c=INK if y<3 else OR; b.plot([m-h,m+h],[y,y],color=c,lw=2.4 if y==2 else 1.8,zorder=2); b.plot(m,y,"o",ms=8,color=c,mfc=c if fill else "white",mec=c,mew=1.6,zorder=3)
    b.text(-13,y+.3,n,fontsize=9,fontweight=w,bbox=dict(fc="white",ec="none",pad=.6),zorder=4); b.text(36,y,f"${m:+.1f}$",ha="left",va="center",fontweight=w)
b.axvline(0,color="#777777",lw=.8,zorder=1); b.set_ylim(-.4,4.75); b.set_yticks([]); b.spines["left"].set_visible(False); b.set_xlim(-14,42); b.set_xticks([-10,0,10,20,30]); b.set_xlabel("Percentage points"); b.grid(axis="x",color=GD,lw=.6); b.set_axisbelow(True); b.tick_params(length=0); f.savefig(f"{O}/one.pdf",bbox_inches="tight")
p=g1-g0; o=np.argsort(p); f,a=plt.subplots(figsize=(3.6,2.9))
for y,i in enumerate(o): a.plot([g0[i],g1[i]],[y,y],color="#c4c4c4",lw=1.6,zorder=1)
a.scatter(g0[o],range(16),s=26,fc="white",ec=OR,lw=1.3,zorder=3,label="matched $g_0$"); a.scatter(g1[o],range(16),s=26,color=OR,zorder=3,label="mismatched $g_1$"); a.axvline(0,color="#777777",lw=.8); a.set_yticks(range(16),[str(S[i]) for i in o],fontsize=6.5); a.set_ylabel("Seed"); a.set_xlabel("Lead of BAS-GRPO (points)"); a.grid(axis="x",color=GD,lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.legend(frameon=False,fontsize=8,loc="lower center",bbox_to_anchor=(.5,1.0),ncol=2,handletextpad=.2); f.savefig(f"{O}/ctdid.pdf",bbox_inches="tight")
