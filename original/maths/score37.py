import json,glob,math,random
import numpy as np
from collections import defaultdict
R=defaultdict(dict)
for f in glob.glob("gpu/res/*_fresh.json"): a,l,m,s,_=f.split("/")[-1][:-5].split("_"); R[a][int(s)]=json.load(open(f))["end"]
K=(("sampled","sampled","per_p"),("greedy","greedy","per_p"),("read","greedy","per_read")); Tq={2:12.706,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365}
V=lambda a,s,k:100*np.array(R[a][s][k[1]][k[2]])
def ci(x): x=np.array(x); h=Tq[len(x)]*x.std(ddof=1)/math.sqrt(len(x)); return f"{x.mean():+.2f} [{x.mean()-h:.2f}, {x.mean()+h:.2f}] n={len(x)}"
def boot(d):   # d: seeds x questions; resample both
    g=np.random.default_rng(1); n,q=d.shape; b=[d[g.integers(n,size=n)][:,g.integers(q,size=q)].mean() for _ in range(4000)]; return "seeds+questions [%.2f, %.2f]"%tuple(np.percentile(b,[2.5,97.5]))
for a in R: print(a,{k[0]:[round(V(a,s,k).mean(),1) for s in sorted(R[a])] for k in K},"len",[round(R[a][s]["sampled"]["len"]) for s in sorted(R[a])],"cut",[round(R[a][s]["sampled"]["cap"],2) for s in sorted(R[a])])
print("Q1 spaced - consec"); S=sorted(set(R["spaced"])&set(R["consec"]))
for k in K: d=np.stack([V("spaced",s,k)-V("consec",s,k) for s in S]); print(" ",k[0],ci(d.mean(1)),boot(d),[round(x,1) for x in d.mean(1)])
print("Q2 arm - untrained; arm - maj")
for a in ("g8","right","maj","spaced","consec"):
    for k in K:
        S=sorted(R[a]); d=np.stack([V(a,s,k)-V("base",0,k) for s in S]); print(" ",a,k[0],"vs untrained",ci(d.mean(1)),boot(d),end="  ")
        T=sorted(set(R[a])&set(R["maj"])); print("" if a=="maj" else "vs maj "+ci([(V(a,s,k)-V("maj",s,k)).mean() for s in T]))
