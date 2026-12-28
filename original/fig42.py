# the four cells of the one-switch experiment, every seed. usage: fig42.py RESDIR OUT
import json,sys,os,numpy as np,matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
BL,OR,INK,GR,GD="#257de0","#f47230","#191919","#666666","#e4e4e4"; R=sys.argv[1]; U=(10,20,30,40)
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"stix","font.size":10,"axes.edgecolor":"#bbbbbb","axes.labelcolor":GR,"xtick.color":GR,"ytick.color":GR,"text.color":INK,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.titlesize":9,"axes.titleweight":"bold","axes.titlelocation":"left"})
S=[s for s in range(401,417) if all(os.path.exists(f"{R}/{g}_{a}_{s}.json") for g in("adapter","merged") for a in("dr","r24"))]
X=lambda g,a:np.array([[100*json.load(open(f"{R}/{g}_{a}_{s}.json"))["acc"][str(u)] for u in U] for s in S])
fig,ax=plt.subplots(1,2,figsize=(6.5,2.75),sharey=True)
for x,(t,g) in zip(ax,(("Mismatched path $g_1$","adapter"),("Matched path $g_0$","merged"))):
    m={}
    for a,c in (("dr",BL),("r24",OR)):
        v=X(g,a); m[a]=v[:,3].mean(); [x.plot(U,r,color=c,lw=.8,alpha=.25,zorder=2) for r in v]; x.plot(U,v.mean(0),color=c,lw=2.2,marker="o",ms=5,mec="white",mew=1.2,zorder=3)
    x.set_title(t); x.set_xticks(U); x.set_xlim(8,48); x.set_ylim(0,85); x.grid(axis="y",color=GD,lw=.6); x.set_axisbelow(True); x.tick_params(length=0); x.set_xlabel("Training updates")
    hi,lo=max(m.values()),min(m.values())
    if hi-lo>5: [x.text(41.2,v,f"{v:.1f}",va="center") for v in (hi,lo)]
    else: x.text(41.2,(hi+lo)/2,f"{max(m.values()):.1f} and\n{min(m.values()):.1f}",va="center")
ax[0].set_ylabel("Held-out accuracy (%)"); fig.legend([plt.Line2D([],[],color=c,lw=2.2,marker="o",ms=5,mec="white") for c in (OR,BL)],["BAS-GRPO","Dr.GRPO"],loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.5,1.06)); fig.tight_layout(); fig.savefig(sys.argv[2],bbox_inches="tight"); print(len(S),"complete seeds")
