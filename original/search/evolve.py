# stages A, B, C; adds jobs to the queue as results come in. usage: evolve.py (first call writes A), evolve.py go (waits)
import json,os,random,sys,time
PY="/venv/main/bin/python"; MIN=float(os.environ.get("RUNMIN","14")); MEM=14.4
def job(n,w,lr,s,ev,pr): return dict(name=f"{n}_{s}_{ev}",cmd=f"RL_MODEL=/workspace/models/qwen15 FRAC=0.45 {PY} search.py '{json.dumps(w)}' {lr} {s} {ev} 40 res/{n}_{s}_{ev}.json",mem=MEM,min=MIN,prio=pr)
DR={"base":1.,"neg":1.}
def rules():
    g=random.Random(39); R={}
    for i in range(32):
        o=lambda q,f:round(f(),3) if g.random()<q else 0.; w=dict(base=round(g.uniform(0,1.5),3),neg=1. if g.random()<.4 else round(g.uniform(0,2),3),group=o(.5,lambda:g.uniform(0,1)),like=o(.5,lambda:g.gauss(0,.7)),len=o(.4,lambda:g.gauss(0,.5)),dup=o(.4,lambda:g.uniform(-1,1)),allwrong=o(.3,lambda:g.uniform(0,.1)),surprise=o(.5,lambda:g.uniform(0,1.5)),pos=o(.4,lambda:g.gauss(0,1.5))); R[f"r{i:02d}"]=w
    return R
R=rules(); seedA=lambda i:101+i%3
if len(sys.argv)==1:
    J=[dict(name="evolve",cmd=f"{PY} evolve.py go",mem=.1,min=1,prio=99)]+[job("drA",DR,"1e-4",s,"search",9) for s in (101,102,103)]+[job("drB",DR,"2e-4",s,"search",9) for s in (101,102,103)]+[job(n,w,"1e-4",seedA(i),"search",8) for i,(n,w) in enumerate(R.items())]
    open("jobs.jsonl","w").write("".join(json.dumps(j)+"\n" for j in J)); print(len(J),"jobs"); sys.exit()
def wait(N):
    while True:
        st=json.load(open("status.json")) if os.path.exists("status.json") else {}
        if all(os.path.exists(f"res/{n}.json") or n in st.get("failed",[])+st.get("held",[]) for n in N): return
        time.sleep(3)
area=lambda n:json.load(open(f"res/{n}.json"))["area"] if os.path.exists(f"res/{n}.json") else None
def add(J): open("jobs.jsonl","a").write("".join(json.dumps(j)+"\n" for j in J))
A=[f"{n}_{seedA(i)}_search" for i,n in enumerate(R)]; D=[f"{d}_{s}_search" for d in ("drA","drB") for s in (101,102,103)]; wait(A+D)
base={d:sum(v)/len(v) for d in ("drA","drB") for v in [[area(f"{d}_{s}_search") for s in (101,102,103) if area(f"{d}_{s}_search") is not None]] if v}
# seeds differ between rules, so each rule is compared with Dr.GRPO (both rates averaged) on its own seed
def gain(n,s): b=[area(f"{d}_{s}_search") for d in ("drA","drB")]; b=[x for x in b if x is not None]; a=area(f"{n}_{s}_search"); return None if a is None or not b else a-sum(b)/len(b)
G={n:gain(n,seedA(i)) for i,n in enumerate(R)}; top=sorted([n for n in G if G[n] is not None],key=lambda n:-G[n])[:8]
B=[(n,s) for n in top for s in (101,102,103) if s!=seedA(int(n[1:]))]; print("A",{n:round(100*v,1) for n,v in G.items() if v is not None},"base",base,"top",top,flush=True)
add([job(n,R[n],"1e-4",s,"search",7) for n,s in B]); wait([f"{n}_{s}_search" for n,s in B])
M={n:sum(v)/3 for n in top for v in [[gain(n,s) for s in (101,102,103)]] if None not in v}; win=sorted(M,key=lambda n:-M[n])[:2]; dr=max(base,key=base.get)
json.dump(dict(stageA=G,stageB=M,win=win,rules={n:R[n] for n in win},dr=dr,base=base),open("res/pick.json","w")); print("B",M,"win",win,dr,flush=True)
add([j for s in range(201,209) for j in [job(n,R[n],"1e-4",s,"final",5) for n in win]+[job(dr,DR,{"drA":"1e-4","drB":"2e-4"}[dr],s,"final",5)]])
