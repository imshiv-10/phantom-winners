# Recomputes every number in the paper from the raw run files. usage: numbers.py > numbers.txt
import json,glob,math,os,sys
import numpy as np
from scipy import stats
I=os.environ.get("RUNS","."); O=f"{I}/search/res"; N=f"{I}/corrected/res"; J=lambda f:json.load(open(f)); U=(10,20,30,40)
def ci(d,q=.975): d=np.asarray(d,float); n=len(d); h=stats.t.ppf(q,n-1)*d.std(ddof=1)/math.sqrt(n); return f"{d.mean():+.2f} [{d.mean()-h:.2f}, {d.mean()+h:.2f}] n={n} wins={int((d>0).sum())}"
old=lambda a:np.array([[100*J(f"{O}/{a}_{s}_final.json")["acc"].get(str(u),np.nan) for u in U] for s in range(201,209)])
new=lambda a,us=U:np.array([[100*J(f"{N}/{a}_{s}.json")["acc"][str(u)] for u in us] for s in range(301,309)])
A={k:old(k) for k in ("r24","r03","drA","drB","drC","drb2","drclip")}; B={k:new(k) for k in ("drb999","r24b999")}; L=tuple(range(10,81,10)); C={k:new(k,L) for k in ("dr","r24","hpo","asymre","ra")}
print("## search"); S=[(os.path.basename(f),J(f)) for f in glob.glob(f"{O}/*_search.json")]; print("search runs",len(S),"final runs",len(glob.glob(f"{O}/*_final.json")),"random rules",len({n.split('_')[0] for n,_ in S if n[0]=="r"}))
print("## flawed trainer: mean curves"); [print(k,np.nanmean(v,0).round(1),"collapsed(<=20 at last)",int((np.where(np.isnan(v[:,3]),v[:,2],v[:,3])<=20).sum())) for k,v in A.items()]
r=A["r24"]
for k in ("drB","drA","drC"):
    print("r24 -",k,"area",ci(r.mean(1)-A[k].mean(1),.9875),"| at40",ci(r[:,3]-A[k][:,3],.9875),"| 95%: area",ci(r.mean(1)-A[k].mean(1)),"at40",ci(r[:,3]-A[k][:,3]))
for k in ("drb2","drclip"): print("r24 -",k,"at30",ci(r[:,2]-A[k][:,2]))
print("## corrected trainer"); [print(k,v.mean(0).round(1)) for k,v in {**B,**C}.items()]
print("beta .999 r24-dr at40",ci(B["r24b999"][:,3]-B["drb999"][:,3]),"area",ci(B["r24b999"].mean(1)-B["drb999"].mean(1)))
print("beta .99  r24-dr at40",ci(C["r24"][:,3]-C["dr"][:,3]),"area40",ci(C["r24"][:,:4].mean(1)-C["dr"][:,:4].mean(1)))
E=lambda k:C[k][:,6:].mean(1)
for k in ("dr","hpo","asymre","ra"): print("END r24 -",k,ci(E("r24")-E(k)))
for k in ("hpo","asymre","ra"): print("END",k,"- dr",ci(E(k)-E("dr")))
print("END means",{k:E(k).mean().round(1) for k in C}); print("change 30-40: flawed dr",ci(A["drA"][:,3]-A["drA"][:,2]),"fixed dr .999",ci(B["drb999"][:,3]-B["drb999"][:,2]))
x=A["r24"][:,3]-A["drA"][:,3]; y=B["r24b999"][:,3]-B["drb999"][:,3]; w=stats.ttest_ind(x,y,equal_var=False); c=w.confidence_interval(.95); print("interaction (gap flawed - gap fixed) at40",(x.mean()-y.mean()).round(2),[round(c.low,2),round(c.high,2)],"p",round(w.pvalue,3))
x=A["r24"].mean(1)-A["drA"].mean(1); y=B["r24b999"].mean(1)-B["drb999"].mean(1); w=stats.ttest_ind(x,y,equal_var=False); c=w.confidence_interval(.95); print("interaction area",(x.mean()-y.mean()).round(2),[round(c.low,2),round(c.high,2)],"p",round(w.pvalue,3),"fixed area gap",ci(y))
for nm,a,b in (("dr",A["drA"][:,3],B["drb999"][:,3]),("r24",A["r24"][:,3],B["r24b999"][:,3])): w=stats.ttest_ind(b,a,equal_var=False); c=w.confidence_interval(.95); print("fixed - flawed at40",nm,round(b.mean()-a.mean(),2),[round(c.low,2),round(c.high,2)])
gn=lambda p,a,S,suf:np.array([np.mean([l["gn"] for l in J(f"{p}/{a}_{s}{suf}.json")["log"] if 31<=l["s"]<=40]) for s in S]); print("gradient norm 31-40",{k:gn(O,k,range(201,209),"_final").mean().round(1) for k in ("drA","r24")},{k:gn(N,k,range(301,309),"").mean().round(1) for k in ("drb999","r24b999")})
print("## random seeds needed: sd of paired gap in fixed trainer",(C["r24"][:,3]-C["dr"][:,3]).std(ddof=1).round(1),"at END",(E("r24")-E("dr")).std(ddof=1).round(1))

