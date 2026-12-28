import json,os,numpy as np
from scipy import stats
F=lambda g,a,s:f"results/{g}_{a}_{s}.json"; S=[s for s in range(401,417) if all(os.path.exists(F(g,a,s)) for g in ("adapter","merged") for a in ("dr","r24"))]
X={(g,a):np.array([[100*json.load(open(F(g,a,s)))["acc"][str(u)] for u in (10,20,30,40)] for s in S]) for g in ("adapter","merged") for a in ("dr","r24")}; print("complete seeds",len(S))
def ci(d): h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5; return d.mean(),d.mean()-h,d.mean()+h
for k,v in X.items(): print(k,v.mean(0).round(1),"at 40",v[:,3].round().astype(int).tolist(),"<=20:",int((v[:,3]<=20).sum()))
G=lambda g,f:f(X[g,"r24"])-f(X[g,"dr"]); e=lambda v:v[:,3]; ar=lambda v:v.mean(1)
for n,f in (("at 40",e),("area",ar)): print(n,"gap mismatch %+.2f [%.2f, %.2f]"%ci(G("adapter",f)),"| gap none %+.2f [%.2f, %.2f]"%ci(G("merged",f)),"| difference %+.2f [%.2f, %.2f]"%ci(G("adapter",f)-G("merged",f)),"| dr none-mismatch %+.2f [%.2f, %.2f]"%ci(f(X["merged","dr"])-f(X["adapter","dr"])))
if len(S)<14: print("NOT TESTED")
else: a=ci(G("adapter",e)-G("merged",e)); b=ci(G("merged",e)); c=ci(e(X["merged","dr"])-e(X["adapter","dr"])); print("MARK 1",a[1]>0,"MARK 2",b[1]>-5 and b[2]<5,"MARK 3",c[1]>0)
