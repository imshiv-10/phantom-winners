import json
PY="/venv/main/bin/python"; J=[]
job=lambda g,a,s,m,p,n:dict(name=n,cmd=f"GRAD={g} RL_MODEL=/workspace/dl44/ready FRAC={14.8/32:.2f} {PY} train45.py {a} 1e-4 {s} 40 res/{n}.json",mem=m,min=14.5,prio=p)
for k,s in enumerate(range(401,417)):
    for a in("dr","r24"): J.append(job("full",a,s,15,20-k,f"full_{a}_{s}"))
open("jobs.jsonl","w").write("".join(json.dumps(j)+"\n" for j in J)); print(len(J),"jobs")
