import json
PY="/venv/main/bin/python"; J=[]
for k,s in enumerate(range(401,417)):
    for g,m in (("adapter",11.5),("merged",8.5)):
        for a in ("dr","r24"): J.append(dict(name=f"{g}_{a}_{s}",cmd=f"GRAD={g} RL_MODEL=/workspace/models/qwen15 FRAC=0.42 {PY} train42.py {a} 1e-4 {s} 40 res/{g}_{a}_{s}.json",mem=m,min=16,prio=20-k))
open("jobs.jsonl","w").write("".join(json.dumps(j)+"\n" for j in J)); print(len(J),"jobs")
