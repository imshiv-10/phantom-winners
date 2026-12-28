import json,os,math,numpy as np
S=range(301,309); A=("dr","r24","nogroup","mask","hpo","asymre","ra"); D={(a,s):json.load(open(f"gpu/res/{a}_{s}.json")) for a in A for s in S if os.path.exists(f"gpu/res/{a}_{s}.json")}
import sys
if "clean" in sys.argv:   # leave out the problems that were in round 39's training pool
    sys.path.insert(0,"bundle"); import tasks as T; key=lambda p:(tuple(sorted(p["nums"])),p["target"])
    def P(st,n,ban):
        o=[]; i=st
        while len(o)<n:
            p=T.make(3,i); i+=1
            if key(p) not in ban: ban.add(key(p)); o.append(key(p))
        return o
    b1=set(); P(1_000_000,300,b1); P(2_000_000,400,b1); old=set(P(0,640,set(b1))); E=P(3_000_000,400,b1); keep=[i for i,k in enumerate(E) if k not in old]; print("kept",len(keep))
    for d in D.values(): d["acc"]={u:sum(q[i] for i in keep)/len(keep) for u,q in d["per_q"].items()}; d["area"]=sum(d["acc"].values())/len(d["acc"])
end=lambda d:50*(d["acc"]["70"]+d["acc"]["80"]); area=lambda d:100*d["area"]
for a in A: k=[s for s in S if (a,s) in D]; print(f"{a:8s} n={len(k)} END {np.mean([end(D[a,s]) for s in k]) if k else 0:.1f}",[round(end(D[a,s])) for s in k],"AREA %.1f"%(np.mean([area(D[a,s]) for s in k]) if k else 0),"curve",[round(100*np.mean([D[a,s]["acc"][str(u)] for s in k])) for u in range(10,81,10)] if k else "")
def ci(a,b,f):
    k=[s for s in S if (a,s) in D and (b,s) in D]
    if len(k)<8: return f"not tested (n={len(k)})",None
    d=np.array([f(D[a,s])-f(D[b,s]) for s in k]); h=2.365*d.std(ddof=1)/math.sqrt(8); return f"{d.mean():+.2f} [{d.mean()-h:.2f}, {d.mean()+h:.2f}]",(d.mean(),d.mean()-h)
R={}
for b in A:
    if b!="r24": x,R[b]=ci("r24",b,end); y,z=ci("r24",b,area); print("r24 -",b,"END",x,"AREA",y); R[b+"_area"]=z
ok=lambda b,m:R[b] and R[b][0]>=m and R[b][1]>0
v=lambda bs,m:"NOT TESTED" if any(R[b] is None for b in bs) else ("MET" if all(R[b][0]>=m-1e-9 and R[b][1]>0 for b in bs) else "NOT MET")
a=v(["dr"],5); a="NOT MET" if a=="MET" and R["dr_area"][0]<=0 else a
print("MARK A",a,"| MARK B",v(["hpo","asymre","ra"],3),"| EXPLANATION",v(["mask"],5))
