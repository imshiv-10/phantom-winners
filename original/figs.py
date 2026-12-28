import json,os,numpy as np,matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
I=os.environ.get("RUNS","."); O=f"{I}/search/res"; N=f"{I}/corrected/res"; J=lambda f:json.load(open(f))
BL,OR,INK,GR,GD="#257de0","#f47230","#191919","#666666","#e4e4e4"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"stix","font.size":10,"axes.edgecolor":"#bbbbbb","axes.labelcolor":GR,"xtick.color":GR,"ytick.color":GR,"text.color":INK,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.titlesize":9,"axes.titleweight":"bold","axes.titlelocation":"left"})
get=lambda f,U:[100*J(f)["acc"][str(u)] for u in U]; U=(10,20,30,40); L=tuple(range(10,81,10))
old=lambda a:np.array([get(f"{O}/{a}_{s}_final.json",U) for s in range(201,209)]); new=lambda a,U=U:np.array([get(f"{N}/{a}_{s}.json",U) for s in range(301,309)])
# Fig 1: the win and its disappearance, every seed
fig,ax=plt.subplots(1,2,figsize=(6.5,2.75),sharey=True)
for x,(t,d,r) in zip(ax,(("Trainer with the mismatch",old("drA"),old("r24")),("Trainer without it",new("drb999"),new("r24b999")))):
    for v,c in ((d,BL),(r,OR)):
        for row in v: x.plot(U,row,color=c,lw=.8,alpha=.28,zorder=2)
        x.plot(U,v.mean(0),color=c,lw=2.2,marker="o",ms=5,mec="white",mew=1.2,zorder=3)
    x.set_title(t); x.set_xticks(U); x.set_xlim(8,47); x.set_ylim(0,80); x.grid(axis="y",color=GD,lw=.6); x.set_axisbelow(True); x.tick_params(length=0); x.set_xlabel("Training updates")
    g=r[:,3].mean()-d[:,3].mean(); a,b=d[:,3].mean(),r[:,3].mean()
    if abs(g)>5: x.text(41,b,f"{b:.1f}",va="center",fontsize=8.5); x.text(41,a,f"{a:.1f}",va="center",fontsize=8.5)
    else: x.text(41,(a+b)/2,f"{a:.1f} and\n{b:.1f}",va="center",fontsize=8.5)
ax[0].set_ylabel("Held-out accuracy (%)"); h=[plt.Line2D([],[],color=c,lw=2.2,marker="o",ms=5,mec="white") for c in (OR,BL)]; fig.legend(h,["BAS-GRPO","Dr.GRPO"],loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.5,1.06)); fig.tight_layout(); fig.savefig("figs/win.pdf",bbox_inches="tight")
# Fig 2: the ladder of checks (gap, 95% interval)
from scipy import stats
def ci(d): h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5; return d.mean(),h
r=old("r24"); g30=lambda a:np.array([get(f"{O}/{a}_{s}_final.json",(30,))[0] for s in range(201,209)])
R=[("Learning rate $2\\times10^{-4}$ (from the search)",r[:,3]-old("drB")[:,3]),("Learning rate $1\\times10^{-4}$",r[:,3]-old("drA")[:,3]),("Learning rate $5\\times10^{-5}$",r[:,3]-old("drC")[:,3]),("Adam $\\beta_2=0.99$ (30 updates)",r[:,2]-g30("drb2")),("Gradient clipping (30 updates)",r[:,2]-g30("drclip")),None,("Matched path, $\\beta_2=0.999$",new("r24b999")[:,3]-new("drb999")[:,3]),("Matched path, $\\beta_2=0.99$",new("r24")[:,3]-new("dr")[:,3]),("Matched path, 70 and 80 updates",new("r24",L)[:,6:].mean(1)-new("dr",L)[:,6:].mean(1))]
fig,x=plt.subplots(figsize=(6.5,2.9)); y=0; yt=[]; yl=[]
for q in R:
    if q is None: x.axhline(y-.0,color="#bbbbbb",lw=.8,ls=(0,(3,3))); y-=1; continue
    m,h=ci(q[1]); c=INK; x.plot([m-h,m+h],[y,y],color=GR,lw=1.6,zorder=2); x.plot(m,y,"o",ms=7,color=c,mec="white",mew=1.2,zorder=3); x.text(61,y,f"{m:+.1f}",ha="right",va="center"); yt.append(y); yl.append(q[0]); y-=1
x.axvline(0,color="#999999",lw=.9); x.set_yticks(yt,yl); x.tick_params(length=0); x.tick_params(axis="y",labelcolor=INK); x.set_xlim(-12,62); x.set_ylim(y+.4,.7); x.grid(axis="x",color=GD,lw=.6); x.set_axisbelow(True); x.spines["left"].set_visible(False); x.set_xlabel("BAS-GRPO minus Dr.GRPO, percentage points (95% interval, 8 paired seeds)"); fig.tight_layout(); fig.savefig("figs/ladder.pdf",bbox_inches="tight")
# Fig 3: maths gains against the right baselines
