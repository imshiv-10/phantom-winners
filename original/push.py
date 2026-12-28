# Across the 32 random rules: does a larger share of push on wrong answers go with a larger late fall? Independent recomputation.
import json,glob,os,numpy as np
from scipy import stats
I=os.environ.get("RUNS","."); O=f"{I}/search/res"; X=[];Y=[]
def share(w,p=.5,K=8):   # share of |coefficient| on wrong answers in a half-right group, from the rule's base and neg only
    b=w.get("base",1.)*p; r=abs(1-b)*p; q=abs(w.get("neg",1.)*b)*(1-p); return q/(q+r)
F={}
for f in sorted(glob.glob(f"{O}/r*_search.json")):
    n=os.path.basename(f).split("_")[0]; F.setdefault(n,[]).append(json.load(open(f)))
for n,D in sorted(F.items()):
    a=[[d["acc"][str(u)] for u in (10,20,30,40)] for d in D]; X.append(share(D[0]["rule"])); Y.append(100*np.mean([max(v)-v[-1] for v in a]))
print("rules",len(X),"spearman",stats.spearmanr(X,Y)); print("Dr.GRPO share",share({"base":1,"neg":1}),"Rule 24",round(share({"base":.812,"neg":.711}),3))
g=lambda a:np.array([100*json.load(open(f"{O}/{a}_{s}_final.json"))["acc"]["40"] for s in range(201,209)]); d=g("r24")-g("drA"); c=g("drA")<=20
print("at 40: all",d.mean().round(1),"collapsed seeds",c.sum(),d[c].mean().round(1),"others",d[~c].mean().round(1),"median",np.median(d).round(1))
