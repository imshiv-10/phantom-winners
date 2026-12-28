# figures for the formal section. usage: premium.py OUTDIR  (real runs, except selection.pdf, which is a labelled simulation)
import json,os,sys,numpy as np,matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
from scipy import stats,integrate
O=sys.argv[1]; R="factorial/results"; S=list(range(401,417))
BL,OR,INK,GR,GD,GN="#257de0","#f47230","#191919","#666666","#e4e4e4","#1a8f6a"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"stix","font.size":9,"axes.edgecolor":"#999999","axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"text.color":INK,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.titlesize":9.5,"axes.titlelocation":"left"})
D={(g,a,s):json.load(open(f"{R}/{g}_{a}_{s}.json")) for g in("adapter","merged") for a in("dr","r24") for s in S}; Y=lambda g,a:np.array([100*D[g,a,s]["acc"]["40"] for s in S])
def ci(x): h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return x.mean(),h
def clean(x,ax="x"): x.grid(axis=ax,color=GD,lw=.6); x.set_axisbelow(True); x.tick_params(length=0)
# 1: CT-DiD, seed by seed
g1,g0=Y("adapter","r24")-Y("adapter","dr"),Y("merged","r24")-Y("merged","dr"); p=g1-g0; o=np.argsort(p); print("sd of phantom gain",p.std(ddof=1).round(2),"n for 20/10/5",[int(np.ceil((stats.norm.ppf(.975)+stats.norm.ppf(.8))**2*p.var(ddof=1)/d**2)) for d in(20,10,5)])
f,(a,b)=plt.subplots(1,2,figsize=(5.5,2.75),gridspec_kw=dict(width_ratios=[1.25,1]))
for y,i in enumerate(o): a.plot([g0[i],g1[i]],[y,y],color="#c4c4c4",lw=1.6,zorder=1)
a.scatter(g0[o],range(16),s=26,color=BL,zorder=3,label="mismatch off"); a.scatter(g1[o],range(16),s=26,color=OR,zorder=3,label="mismatch on"); a.axvline(0,color="#777777",lw=.8); a.set_yticks(range(16),[str(S[i]) for i in o],fontsize=6.5); a.set_ylabel("Seed"); a.set_xlabel("Lead of BAS-GRPO (points)"); a.set_title("(a) Paired leads"); clean(a); a.legend(frameon=False,fontsize=7.5,loc="lower center",bbox_to_anchor=(.5,1.1),ncol=2,handletextpad=.2,columnspacing=1)
for y,(n,v,c) in enumerate((("Phantom gain $\\hat\\Phi$",p,INK),("Lead, mismatch off $\\hat G(0)$",g0,BL),("Lead, mismatch on $\\hat G(1)$",g1,OR))):
    m,h=ci(v); b.plot([m-h,m+h],[y,y],color=c,lw=2); b.plot(m,y,"o",ms=7,color=c,mec="white"); b.text(m,y+.2,f"${m:+.1f}$",ha="center",va="bottom"); b.text(-14,y+.46,n,ha="left",va="bottom",fontsize=8.5)
b.axvline(0,color="#777777",lw=.8); b.set_ylim(-.4,3); b.set_yticks([]); b.spines["left"].set_visible(False); b.set_xlim(-15,37); b.set_xlabel("Points (mean and 95% interval)"); b.set_title("(b) CT-DiD estimates"); clean(b); f.tight_layout(); f.savefig(f"{O}/ctdid.pdf",bbox_inches="tight")
# 2: selection law, simulated
sg,sp,se=2.,6.,8.; sy=(sg**2+sp**2+se**2)**.5; M=[1,2,4,8,16,32,64,128,256]; emax=lambda m:integrate.quad(lambda x:x*m*stats.norm.pdf(x)*stats.norm.cdf(x)**(m-1),-10,10)[0]; E=np.array([emax(m) for m in M]); print("e_32",emax(32).round(3) if hasattr(emax(32),"round") else round(emax(32),3)); rng=np.random.default_rng(0); T=[]
for m in M:
    r=[]
    for _ in range(40): g,q,e=(rng.normal(0,s,(500,m)) for s in(sg,sp,se)); j=(g+q+e).argmax(1); k=np.arange(500); r.append([(g+q+e)[k,j].mean(),(g+q)[k,j].mean(),q[k,j].mean(),g[k,j].mean()])
    T.append(np.mean(r,0))
T=np.array(T); f,x=plt.subplots(figsize=(5.5,2.5))
for i,(n,v,c) in enumerate((("measured in search",sy**2,GR),("same trainer, fresh seeds",sg**2+sp**2,OR),("trainer bias (SATB)",sp**2,INK),("without the flaw",sg**2,GN))): x.plot(M,E*v/sy,color=c,lw=1.8,ls="--" if i==2 else "-"); x.plot(M,T[:,i],"o",ms=4.5,color=c,mec="white",mew=.6); x.text(290,E[-1]*v/sy+(.9 if i==1 else -.9 if i==2 else 0),n,va="center",color=INK,fontsize=8.5)
x.set_xscale("log",base=2); x.set_xticks(M,[str(m) for m in M]); x.set_xlim(.9,3200); x.set_xlabel("Number of candidate rules $M$"); x.set_ylabel("Expected lead of the\nselected rule (points)"); x.spines["bottom"].set_bounds(1,256); clean(x,"y"); f.tight_layout(); f.savefig(f"{O}/selection.pdf",bbox_inches="tight")
# 3: size of the mismatch and of the gradient during training
f,(a,b)=plt.subplots(1,2,figsize=(5.5,2.3)); q=[1,5,10,15,20,25,30,35,40]
for r,c,n in(("r24",OR,"BAS-GRPO"),("dr",BL,"Dr.GRPO")):
    v=np.array([[[e["mm"]["absd"] for e in D["adapter",r,s]["log"] if e["s"]==u][0] for u in q] for s in S])*100; h=v.std(0,ddof=1)/4; a.plot(q,v.mean(0),color=c,lw=1.8,marker="o",ms=4,mec="white",label=n); a.fill_between(q,v.mean(0)-h,v.mean(0)+h,color=c,alpha=.15,lw=0)
    for g,l in(("adapter","-"),("merged",":")): v=np.array([[np.mean([e["gn"] for e in D[g,r,s]["log"] if u<e["s"]<=u+5]) for u in range(0,40,5)] for s in S]); b.plot(np.arange(3,41,5),np.median(v,0),color=c,lw=1.8,ls=l)
a.axhline(0,color="#777777",lw=1,ls=":"); a.set_title("(a) Size of the mismatch"); a.set_ylabel("Mean $100\\,|\\Delta\\log p|$ per token",fontsize=8.5); a.legend(frameon=False,fontsize=7.5); b.set_title("(b) Gradient norm"); b.set_ylabel("Median over 16 runs"); b.set_ylim(0); b.legend([plt.Line2D([],[],color=INK,ls=l) for l in("-",":")],["mismatched $g_1$","matched $g_0$"],frameon=False,fontsize=7.5,loc="lower right")
for x in(a,b): x.set_xlabel("Training updates"); clean(x,"y")
f.tight_layout(); f.savefig(f"{O}/mismatch.pdf",bbox_inches="tight")
# 4: MATH, corrected trainer, 8 seeds
N="maths_corrected/results"; base=json.load(open("maths/res/base_0_0_0_fresh.json"))["end"]; f,x=plt.subplots(figsize=(5.5,1.75)); yt=[]
for j,(k,t) in enumerate((("sampled","Sampled answers"),("greedy","Greedy answers"))):
    for i,(r,n,c) in enumerate((("g8","Dr.GRPO, with the answer key",BL),("maj","majority agreement, no answer key",GN))):
        m,h=ci(np.array([100*(json.load(open(f"{N}/{r}_merged_{s}.json"))["end"][k]["p"]-base[k]["p"]) for s in range(71,79)])); y=-(j*2.6+i); x.barh(y,m,.78,color=c,label=n if j==0 else None); x.plot([m-h,m+h],[y,y],color=INK,lw=1.2); x.text(m+h+.5,y,f"$+{m:.1f}$",va="center")
    yt.append((-(j*2.6+.5),t))
x.set_yticks([a for a,_ in yt],[b for _,b in yt]); x.set_xlim(0,36); x.set_xlabel("Gain over the untrained model (points)"); clean(x); x.legend(frameon=False,fontsize=8,loc="lower right"); f.tight_layout(); f.savefig(f"{O}/maths.pdf",bbox_inches="tight")
