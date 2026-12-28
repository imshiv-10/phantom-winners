# final stage: rule minus Dr.GRPO, paired by seed, 97.5% t-interval (two rules)
import json,glob,math
import numpy as np
pk=json.load(open("gpu/res/pick.json")); L=lambda n,s:json.load(open(f"gpu/res/{n}_{s}_final.json")); S=range(201,209); t975={7:2.841}   # t quantile .9875, 7 df
print("drB area",[round(100*L("drB",s)["area"],1) for s in S],"end",[round(100*L("drB",s)["acc"]["40"]) for s in S])
for n in pk["win"]:
    print(n,pk["rules"][n],"area",[round(100*L(n,s)["area"],1) for s in S],"end",[round(100*L(n,s)["acc"]["40"]) for s in S])
    for k,f in (("area",lambda d:d["area"]),*[(f"at {u}",lambda d,u=u:d["acc"][str(u)]) for u in (10,20,30,40)]):
        d=np.array([100*(f(L(n,s))-f(L("drB",s))) for s in S]); h=t975[len(d)-1]*d.std(ddof=1)/math.sqrt(len(d)); print("  ",k,f"{d.mean():+.2f} [{d.mean()-h:.2f}, {d.mean()+h:.2f}]")
