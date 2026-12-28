import json,os,numpy as np
from scipy import stats
A=lambda f:100*sum(json.load(open(f))["per_q"]["40"])/400; O=os.environ.get("OLD","../factorial/results"); N=os.environ.get("RES","results")
S=[s for s in range(401,417) if all(os.path.exists(f"{N}/hybrid_{a}_{s}.json") for a in("dr","r24"))]; Y={(g,a):np.array([A(f"{N if g=='hybrid' else O}/{g}_{a}_{s}.json") for s in S]) for g in("adapter","hybrid","merged") for a in("dr","r24")}
def ci(x): h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return x.mean(),x.mean()-h,x.mean()+h
f=lambda x:"%+.2f [%.2f, %.2f]"%ci(x); print("seeds",len(S),{k:round(v.mean(),1) for k,v in Y.items()}); L=lambda g:Y[g,"r24"]-Y[g,"dr"]
m1=Y["hybrid","dr"]-Y["adapter","dr"]; m2=L("adapter")-L("hybrid"); print("lead hybrid",f(L("hybrid"))); print("1 mismatch cost to dr",f(m1)); print("2 phantom, arithmetic fixed",f(m2)); print("arithmetic alone, dr",f(Y["hybrid","dr"]-Y["merged","dr"]),"r24",f(Y["hybrid","r24"]-Y["merged","r24"]))
print("NOT TESTED" if len(S)<14 else ("MARK 1",ci(m1)[1]>0,"MARK 2",ci(m2)[1]>0))
for a,s in(("dr",401),("dr",407),("r24",401),("r24",403)):
    p=f"{N}/repack_{a}_{s}.json"
    if os.path.exists(p): print("repack",a,s,A(f"{O}/merged_{a}_{s}.json"),"->",A(p))
