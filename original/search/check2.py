import json,sys
s=open("search.py").read(); a='opt=torch.optim.Adam(P,lr=LR);'; b='    if n: opt.step(); sync()'; assert s.count(a)==1 and s.count(b)==1
s=s.replace(a,'opt=torch.optim.Adam(P,lr=LR,betas=(.9,float(os.environ.get("BETA2",".999"))));').replace(b,'    if n>float(os.environ.get("CLIP","1e9")):\n        for p in P:\n            if p.grad is not None: p.grad.mul_(float(os.environ["CLIP"])/n)\n'+b)
open("search2.py","w").write(s)
sys.argv=["evolve.py"]; exec(open("evolve.py").read().split("if len(sys.argv)==1:")[0]); J=[]
for sd in range(201,209):
    for n,e in (("drb2","BETA2=.99"),("drclip","CLIP=1.0")):
        j=job(n,DR,"1e-4",sd,"final",5); j["cmd"]=e+" "+j["cmd"].replace("search.py","search2.py").replace(" 40 res"," 30 res"); j["min"]=10.5; J.append(j)
if "drb2" not in open("jobs.jsonl").read(): open("jobs.jsonl","a").write("".join(json.dumps(j)+"\n" for j in J))
