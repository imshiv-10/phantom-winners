# usage: search.py RULE.json LR SEED EVALSET UPDATES OUT ; Countdown, one update per batch, coefficients from rule()
import sys,os,json,math,time,random,collections,torch,torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model
import tasks as T
RULE=json.loads(sys.argv[1]); LR,SEED,EV,UP,OUT=float(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),sys.argv[6]
B,K,CAP=16,8,384; TB=int(os.environ.get("TOKB","1600"))//int(os.environ.get("TRY","1")); torch.cuda.set_per_process_memory_fraction(float(os.environ.get("FRAC","0.45")))
M=os.environ["RL_MODEL"]; tok=AutoTokenizer.from_pretrained(M,padding_side="left"); PAD=tok.convert_tokens_to_ids("<|endoftext|>"); EOS={tok.eos_token_id,PAD}
SYS="Try a few combinations briefly, then put the final expression within \\boxed{}."
def problems(start,n,ban):
    out=[]; i=start
    while len(out)<n:
        p=T.make(3,i); i+=1; k=(tuple(sorted(p["nums"])),p["target"])
        if k not in ban: ban.add(k); out.append(p)
    return out
ban=set(); HS=problems(1_000_000,300,ban); HF=problems(2_000_000,400,ban); TR=problems(0,40*B,ban); random.Random(1000+SEED).shuffle(TR); E_=HS if EV=="search" else HF
enc=lambda p:tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":f"Using the numbers {p['nums']}, create an expression that equals {p['target']}. You can use +, -, *, / and parentheses, and each number exactly once."}],tokenize=True,add_generation_prompt=True,return_dict=False)
load=lambda:AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
gen=load().requires_grad_(False); torch.manual_seed(SEED); net=get_peft_model(load(),LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM")).eval()
P=[p for p in net.parameters() if p.requires_grad]
for p in P: p.data=p.data.float()
opt=torch.optim.Adam(P,lr=LR); gm=dict(gen.named_modules()); PAIR=[(gm[n[len("base_model.model."):]],m) for n,m in net.named_modules() if hasattr(m,"lora_A") and hasattr(m,"base_layer")]; assert len(PAIR)==7*gen.config.num_hidden_layers
@torch.no_grad()
def sync():
    for g,m in PAIR: g.weight.copy_((m.base_layer.weight.float()+m.scaling["default"]*(m.lora_B["default"].weight@m.lora_A["default"].weight)).to(g.weight.dtype))
@torch.no_grad()
def write(ids,seed,sample=True,bs=128):
    torch.manual_seed(seed); od=sorted(range(len(ids)),key=lambda i:len(ids[i])); out=[None]*len(ids)
    for j in range(0,len(ids),bs):
        c=od[j:j+bs]; L=max(len(ids[i]) for i in c); x=torch.tensor([[PAD]*(L-len(ids[i]))+ids[i] for i in c]).cuda(); m=torch.tensor([[0]*(L-len(ids[i]))+[1]*len(ids[i]) for i in c]).cuda()
        o=gen.generate(input_ids=x,attention_mask=m,**(dict(do_sample=True,temperature=1.,top_p=1.,top_k=0) if sample else dict(do_sample=False)),repetition_penalty=1.,max_new_tokens=CAP,pad_token_id=PAD)[:,L:].tolist()
        for i,r in zip(c,o): k=next((t for t,v in enumerate(r) if v in EOS),None); out[i]=r if k is None else r[:k+1]
    return out
text=lambda z:tok.decode(z,skip_special_tokens=True)
def packs(ids,zs,sel):   # right-padded groups of at most TB tokens
    od=sorted(sel,key=lambda i:-len(ids[i])-len(zs[i])); c=[]
    for i in od:
        L=len(ids[(c+[i])[0]])+len(zs[(c+[i])[0]])
        if c and L*(len(c)+1)>TB: yield c; c=[]
        c.append(i)
    if c: yield c
def batch(ids,zs,c): S=[ids[i]+zs[i] for i in c]; L=max(map(len,S)); return torch.tensor([s+[PAD]*(L-len(s)) for s in S]).cuda()
@torch.no_grad()
def logps(ids,zs):   # log p of every token under the current model
    out=[None]*len(zs)
    for c in packs(ids,zs,range(len(zs))):
        h=gen.model(input_ids=batch(ids,zs,c)).last_hidden_state
        for r,i in enumerate(c): out[i]=-F.cross_entropy(F.linear(h[r,len(ids[i])-1:len(ids[i])+len(zs[i])-1],gen.lm_head.weight).float(),torch.tensor(zs[i]).cuda(),reduction="none")
    return out
def rule(R,lp,tx,w):   # R: B x K rewards; returns one coefficient per answer and one weight per token (mean 1 per answer); w all zero except base=1, neg=1 is Dr.GRPO
    p=R.mean(1,keepdim=True); g=lambda k:w.get(k,0.); z=lambda v:(v-v.mean(1,keepdim=True))/(v.std(1,keepdim=True,correction=0)+1e-6)
    ref=R-p; b=w.get("base",1.)*p; c=torch.where(R>0,R-b,-w.get("neg",1.)*b-g("allwrong")*(p==0).float())
    ml=torch.tensor([v.mean().item() for v in lp]).view(B,K); ln=torch.tensor([float(len(v)) for v in lp]).view(B,K); box=[T.boxed(t) or f"none{i}" for i,t in enumerate(tx)]; n=torch.tensor([float(box[i//K*K:i//K*K+K].count(box[i])) for i in range(B*K)]).view(B,K)
    c=c*(p*(1-p)+.05)**(-g("group"))*torch.exp(g("like")*z(ml)+g("len")*z(ln))*n**g("dup")
    s=c.abs().sum(); c=c*(ref.abs().sum()/s) if s>0 else c     # same total size as Dr.GRPO on this batch
    tw=[]
    for v in lp: t=torch.linspace(-.5,.5,len(v)).cuda() if len(v)>1 else torch.zeros(1).cuda(); q=(1-v.exp()).clamp_min(1e-3)**g("surprise")*torch.exp(g("pos")*t); tw.append(q/q.mean())
    return c.flatten().tolist(),tw
def step(ids,zs,c,tw):   # ascend sum_i c_i/(B K) sum_t tw_it log p(token_it)
    opt.zero_grad(); W=net.base_model.model.lm_head.weight
    for k in packs(ids,zs,[i for i in range(len(zs)) if c[i]]):
        with torch.autocast("cuda",dtype=torch.bfloat16): h=net.base_model.model.model(input_ids=batch(ids,zs,k)).last_hidden_state
        d=h.detach().requires_grad_()
        for r,i in enumerate(k):
            q=len(ids[i])-1; t=torch.tensor(zs[i]).cuda()
            for u in range(0,len(t),256): (c[i]/(B*K)*(tw[i][u:u+256]*F.cross_entropy(F.linear(d[r,q+u:q+min(len(t),u+256)],W).float(),t[u:u+256],reduction="none")).sum()).backward()
        h.backward(d.grad)
    n=math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in P if p.grad is not None)); assert math.isfinite(n)
    if n: opt.step(); sync()
    return n
def held(): z=write([enc(p) for p in E_],0,False,200); return [int(T.check(text(v),p)) for v,p in zip(z,E_)],sum(map(len,z))/len(z)
sync(); t0=time.time(); log=[]; H={}
for s in range(1,UP+1):
    ts=time.time(); D=TR[(s-1)*B:s*B]; ids=[enc(p) for p in D for _ in range(K)]; zs=write(ids,SEED*100003+s); tx=[text(z) for z in zs]; R=torch.tensor([float(T.check(tx[i],D[i//K])) for i in range(B*K)]).view(B,K); tg=time.time()-ts
    n=0.
    if R.sum()>0: c,tw=rule(R,logps(ids,zs),tx,RULE); n=step(ids,zs,c,tw)
    log.append(dict(s=s,r=R.mean().item(),len=sum(map(len,zs))/len(zs),gn=n,gen=tg,sec=time.time()-ts)); print(s,f"r {R.mean():.3f} len {log[-1]['len']:.0f} gn {n:.3g} gen {tg:.1f}s step {time.time()-ts:.1f}s mem {torch.cuda.max_memory_allocated()/2**30:.1f}",flush=True)
    if s%10==0: H[s],l=held(); print("held",s,sum(H[s])/len(H[s]),round(l),flush=True)
acc={k:sum(v)/len(v) for k,v in H.items()}; json.dump(dict(rule=RULE,lr=LR,seed=SEED,ev=EV,acc=acc,area=sum(acc.values())/max(1,len(acc)),per_q=H,log=log,sec=time.time()-t0),open(OUT+".tmp","w")); os.replace(OUT+".tmp",OUT); print("DONE",acc,f"{time.time()-t0:.0f}s",flush=True)
