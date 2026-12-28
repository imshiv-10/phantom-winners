import json
PY="/venv/main/bin/python"; J=[]
job=lambda g,a,s,m,p,n:dict(name=n,cmd=f"GRAD={g} RL_MODEL=/workspace/dl44/ready FRAC={m/32:.2f} {PY} train44.py {a} 1e-4 {s} 40 res/{n}.json",mem=m,min=15,prio=p)
for k,s in enumerate(range(401,417)):
    for a in("dr","r24"): J.append(job("hybrid",a,s,14.5,20-k,f"hybrid_{a}_{s}"))
for a,s in(("dr",401),("dr",407),("r24",401),("r24",403)): J.append(job("merged",a,s,14.5,1,f"repack_{a}_{s}"))
open("jobs.jsonl","w").write("".join(json.dumps(j)+"\n" for j in J)); print(len(J),"jobs")
