# secondary, descriptive (no marks): independent recount from per-question answers, medians, robustness, measured mismatch
import json,os,numpy as np
from scipy import stats
S=range(401,417); R=os.environ.get("RES","results"); L={(g,a,s):json.load(open(f"{R}/{g}_{a}_{s}.json")) for g in("adapter","merged") for a in("dr","r24") for s in S}
Y={(g,a):np.array([100*np.mean(L[g,a,s]["per_q"]["40"]) for s in S]) for g in("adapter","merged") for a in("dr","r24")}
Q=[{tuple(sorted(L[k]["acc"])) for k in L},{len(L[k]["per_q"]["40"]) for k in L}]; print("shape",Q)
gm=Y["adapter","r24"]-Y["adapter","dr"]; g0=Y["merged","r24"]-Y["merged","dr"]; d=gm-g0
def ci(d): h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5; return f"{d.mean():+.2f} [{d.mean()-h:.2f}, {d.mean()+h:.2f}]"
for n,x in(("gap with",gm),("gap without",g0),("phantom",d),("dr cost",Y["merged","dr"]-Y["adapter","dr"]),("r24 cost",Y["merged","r24"]-Y["adapter","r24"])): print(n,ci(x),"median %.1f"%np.median(x),"positive %d/16"%(x>0).sum(),"t p %.4f"%stats.ttest_1samp(x,0).pvalue,"wilcoxon p %.4f"%stats.wilcoxon(x).pvalue)
print("identical at 10?",[(a,np.round([100*(L["adapter",a,s]["acc"]["10"]-L["merged",a,s]["acc"]["10"]) for s in S],1).tolist()) for a in("dr","r24")])
for a in("dr","r24"):
    for g in("adapter","merged"):
        st=sorted({e["s"] for e in L[g,a,401]["log"] if e.get("mm")}); print(g,a,"mm |diff| nats/answer?",[(q,round(float(np.mean([[e["mm"]["absd"] for e in L[g,a,s]["log"] if e["s"]==q][0] for s in S])),4)) for q in st])
        print("   kl",[(q,round(float(np.mean([[e["mm"]["kl"] for e in L[g,a,s]["log"] if e["s"]==q][0] for s in S])),5)) for q in st],"big",[round(float(np.mean([[e["mm"]["big"] for e in L[g,a,s]["log"] if e["s"]==q][0] for s in S])),4) for q in st])
        print("   gn 31-40",round(float(np.mean([np.mean([e["gn"] for e in L[g,a,s]["log"] if e["s"]>30]) for s in S])),2))
