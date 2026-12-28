import json,os,numpy as np
from scipy import stats
O=os.environ.get("OLD","../maths/res"); N=os.environ.get("RES","results"); L=lambda f:json.load(open(f))["end"]
b=L(f"{O}/base_0_0_0_fresh.json"); F=lambda a,s:f"{N}/{a}_merged_{s}.json"; S=[s for s in range(71,79) if all(os.path.exists(F(a,s)) for a in("g8","maj"))]; print("complete seeds",len(S))
def ci(x): x=np.array(x,float); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return x.mean(),x.mean()-h,x.mean()+h
f=lambda t:"%+.2f [%.2f, %.2f]"%t
G=lambda a,k,m:np.array([100*(L(F(a,s))[k][m]-b[k][m]) for s in S])
for k in("sampled","greedy"):
    for m in("p","read"): print(k,m,"untrained %.1f"%(100*b[k][m]),"| Dr.GRPO",f(ci(G("g8",k,m))),"| maj",f(ci(G("maj",k,m))),"| Dr.GRPO-maj",f(ci(G("g8",k,m)-G("maj",k,m))),(G("g8",k,m)-G("maj",k,m)).round(1).tolist())
A=ci(G("g8","sampled","p")-G("g8","greedy","p")); B=[ci(G("g8","greedy",m)-G("maj","greedy",m)) for m in("p","read")]; print("A sampled gain - greedy gain",f(A))
if len(S)<7: print("NOT TESTED")
else: print("MARK A",A[1]>10,"MARK B",[x[0]>=3 and x[1]>0 for x in B])
T=[s for s in S if s<75]
for a in("g8","maj"):
    for k in("sampled","greedy"): print("descriptive, old minus new trainer",a,k,f(ci([100*(L(f"{O}/{a}_1e-4_0_{s}_fresh.json")[k]["p"]-L(F(a,s))[k]["p"]) for s in T]))) if len(T)>1 else None
