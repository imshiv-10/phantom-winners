# round 45: GRAD=full gives every layer the values of the merged weights and the complete backward pass of the adapter path (base branch plus bf16 adapter branch, also for the input)
# round 44: train42.py plus GRAD=hybrid: activations come from the merged weights (no mismatch), A and B get their gradient through the adapter arithmetic (bf16 factors and products)
# usage: GRAD=merged|adapter|hybrid train44.py ARM LR SEED UPDATES OUT ; Countdown, one update per batch. The merged, rounded weights always write the answers and are scored.
# GRAD=merged: the same weights also carry the gradient (no mismatch). GRAD=adapter: a second copy, base weights plus unrounded adapter as in PEFT, carries it (the usual mismatch). Everything else is shared.
import sys,os,json,math,time,random,collections,torch,torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
import tasks as T
ARM,LR,SEED,UP,OUT=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; GRAD=os.environ["GRAD"]; assert ARM in("dr","r24") and GRAD in("merged","adapter","hybrid","full"); TEST="TESTRUN" in os.environ; DEV="cuda" if torch.cuda.is_available() else "mps"
B,K,CAP=(4,4,48) if TEST else (16,8,384); TB=int(os.environ.get("TOKB","1600"))//int(os.environ.get("TRY","1"))
if DEV=="cuda": torch.cuda.set_per_process_memory_fraction(float(os.environ.get("FRAC","0.45")))
M=os.environ["RL_MODEL"]; tok=AutoTokenizer.from_pretrained(M,padding_side="left"); PAD=tok.convert_tokens_to_ids("<|endoftext|>"); EOS={tok.eos_token_id,PAD}
SYS="Try a few combinations briefly, then put the final expression within \\boxed{}."
def problems(start,n,ban):
    out=[]; i=start
    while len(out)<n:
        p=T.make(3,i); i+=1; k=(tuple(sorted(p["nums"])),p["target"])
        if k not in ban: ban.add(k); out.append(p)
    return out
ban=set(); problems(0,3000,ban); problems(1_000_000,300,ban); problems(2_000_000,400,ban); problems(3_000_000,400,ban); E_=problems(4_000_000,8 if TEST else 400,ban); TR=problems(5_000_000,40*B,ban); random.Random(1000+SEED).shuffle(TR); assert UP<=40   # nothing from rounds 39 or 40
enc=lambda p:tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":f"Using the numbers {p['nums']}, create an expression that equals {p['target']}. You can use +, -, *, / and parentheses, and each number exactly once."}],tokenize=True,add_generation_prompt=True,return_dict=False)
gen=AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,attn_implementation="sdpa").to(DEV).eval().requires_grad_(False); torch.manual_seed(SEED); R_,SC=16,2.   # LoRA r16, alpha 32
class Ad: pass
AD=[]
for n,m in gen.named_modules():
    if n.split(".")[-1] in("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"):
        a=Ad(); a.m=m; a.W0=m.weight.detach().cpu().clone(); a.A=torch.empty(R_,m.in_features); torch.nn.init.kaiming_uniform_(a.A,a=math.sqrt(5)); a.A=a.A.to(DEV); a.B=torch.zeros(m.out_features,R_,device=DEV); a.A.grad=torch.zeros_like(a.A); a.B.grad=torch.zeros_like(a.B); m.weight.requires_grad_(True); AD.append(a)
assert len(AD)==7*gen.config.num_hidden_layers; P=[v for a in AD for v in (a.A,a.B)]; opt=torch.optim.Adam(P,lr=LR,betas=(.9,.999))
net=gen
if GRAD=="adapter":
    net=AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,attn_implementation="sdpa").to(DEV).eval().requires_grad_(False); nm=dict(net.named_modules()); gn_={id(m):n for n,m in gen.named_modules()}
    for a in AD:
        a.m.weight.requires_grad_(False); a.A.requires_grad_(True); a.B.requires_grad_(True)
        def hook(mod,x,y,a=a): return y+(SC*F.linear(F.linear(x[0],a.A.to(y.dtype)),a.B.to(y.dtype))).to(y.dtype)   # bf16 products, as autocast does
        nm[gn_[id(a.m)]].register_forward_hook(hook)
if GRAD=="hybrid":
    for a in AD:
        a.m.weight.requires_grad_(False); a.A.requires_grad_(True); a.B.requires_grad_(True)
        def hook(mod,x,y,a=a):
            if not torch.is_grad_enabled(): return y
            v=x[0].detach(); d=(SC*F.linear(F.linear(v,a.A.to(y.dtype)),a.B.to(y.dtype))).to(y.dtype); return y+(d-d.detach())   # value unchanged; x gets its gradient from the merged weight only
        a.m.register_forward_hook(hook)
if GRAD=="full":
    for a in AD:
        a.m.weight.requires_grad_(False); a.A.requires_grad_(True); a.B.requires_grad_(True); a.W0d=a.W0.to(DEV)
        def hook(mod,x,y,a=a):
            if not torch.is_grad_enabled(): return y
            v=x[0]; z=F.linear(v,a.W0d)+(SC*F.linear(F.linear(v,a.A.to(y.dtype)),a.B.to(y.dtype))).to(y.dtype); return y.detach()+(z-z.detach())   # value: merged weights; gradient: base and adapter branches
        a.m.register_forward_hook(hook)
@torch.no_grad()
def sync():
    for a in AD: a.m.weight.copy_((a.W0.to(DEV).float()+SC*(a.B@a.A)).to(a.W0.dtype))
@torch.no_grad()
def pull():   # chain rule from the merged weight to the adapter, after every backward, in fp32
    for a in AD: g=a.m.weight.grad.float(); a.A.grad+=SC*(a.B.T@g); a.B.grad+=SC*(g@a.A.T); a.m.weight.grad=None
@torch.no_grad()
def write(ids,seed,sample=True,bs=128):
    torch.manual_seed(seed); od=sorted(range(len(ids)),key=lambda i:len(ids[i])); out=[None]*len(ids)
    for j in range(0,len(ids),bs):
        c=od[j:j+bs]; L=max(len(ids[i]) for i in c); x=torch.tensor([[PAD]*(L-len(ids[i]))+ids[i] for i in c]).to(DEV); m=torch.tensor([[0]*(L-len(ids[i]))+[1]*len(ids[i]) for i in c]).to(DEV)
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
def batch(ids,zs,c): S=[ids[i]+zs[i] for i in c]; L=max(map(len,S)); return torch.tensor([s+[PAD]*(L-len(s)) for s in S]).to(DEV)
def rule(R):   # B x K rewards -> one coefficient per answer
    p=R.mean(1,keepdim=True); ok=R>0; dr=R-p
    if ARM=="dr": c=dr
    elif ARM=="hpo": c=torch.where(ok,dr,.7*dr)
    elif ARM=="asymre": c=dr+.05
    elif ARM=="ra": c=torch.where(p==1,torch.full_like(R,1/(K+1)),dr)
    else:
        b=.812*p; c=torch.where(ok,R-b,-.711*b)
        if ARM!="nogroup": c=c*(p*(1-p)+.05)**(-.23)
        if ARM=="mask": c=torch.where(p==1,torch.zeros_like(c),c)
        q=c.abs().sum(); c=c*(dr.abs().sum()/q) if q>0 else c
    return c.flatten().tolist()
def step(ids,zs,c):   # ascend sum_i c_i/(B K) sum_t log p(token_it)
    W=gen.lm_head.weight
    for v in P: v.grad.zero_()
    for k in packs(ids,zs,[i for i in range(len(zs)) if c[i]]):
        h=net.model(input_ids=batch(ids,zs,k),use_cache=False).last_hidden_state
        d=h.detach().requires_grad_()
        for r,i in enumerate(k):
            q=len(ids[i])-1; t=torch.tensor(zs[i]).to(DEV)
            for u in range(0,len(t),256): (c[i]/(B*K)*F.cross_entropy(F.linear(d[r,q+u:q+min(len(t),u+256)],W).float(),t[u:u+256],reduction="sum")).backward()
        h.backward(d.grad)
        if GRAD=="merged": pull()
    n=math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in P if p.grad is not None)); assert math.isfinite(n)
    if n and not os.environ.get("NOSTEP"): opt.step(); sync()
    return n
@torch.no_grad()
def gap(ids,zs):   # how far the training policy is from the one that wrote the answers, on 16 answers
    v=[]; W=gen.lm_head.weight
    for k in packs(ids,zs,range(0,len(zs),max(1,len(zs)//16))):
        x=batch(ids,zs,k); h=[m.model(input_ids=x,use_cache=False).last_hidden_state for m in (gen,net)]
        for r_,i in enumerate(k): q=len(ids[i])-1; t=torch.tensor(zs[i]).to(DEV); f=[F.cross_entropy(F.linear(e[r_,q:q+len(t)],W).float(),t,reduction="none") for e in h]; v.append((f[1]-f[0]).cpu())
    v=torch.cat(v); return dict(kl=v.mean().item(),absd=v.abs().mean().item(),big=(v.abs()>.1).float().mean().item(),n=len(v))
def held(): z=write([enc(p) for p in E_],0,False,200); return [int(T.check(text(v),p)) for v,p in zip(z,E_)],sum(map(len,z))/len(z)
sync(); t0=time.time(); log=[]; H={}
for s in range(1,UP+1):
    ts=time.time(); D=TR[(s-1)*B:s*B]; ids=[enc(p) for p in D for _ in range(K)]; zs=write(ids,SEED*100003+s); tx=[text(z) for z in zs]; R=torch.tensor([float(T.check(tx[i],D[i//K])) for i in range(B*K)]).view(B,K); tg=time.time()-ts
    n=0.; mm=gap(ids,zs) if s==1 or s%5==0 else None
    c=rule(R)
    if any(c): n=step(ids,zs,c)
    log.append(dict(s=s,mm=mm,r=R.mean().item(),full=(R.mean(1)==1).float().mean().item(),none=(R.sum(1)==0).float().mean().item(),len=sum(map(len,zs))/len(zs),gn=n,gen=tg,sec=time.time()-ts)); print(s,f"r {R.mean():.3f} len {log[-1]['len']:.0f} gn {n:.3g} gen {tg:.1f}s step {time.time()-ts:.1f}s mem {(torch.cuda.max_memory_allocated()/2**30 if DEV=="cuda" else 0):.1f}",flush=True)
    if s%10==0: H[s],l=held(); print("held",s,sum(H[s])/len(H[s]),round(l),flush=True)
acc={k:sum(v)/len(v) for k,v in H.items()}; json.dump(dict(arm=ARM,grad=GRAD,lr=LR,seed=SEED,acc=acc,area=sum(acc.values())/max(1,len(acc)),per_q=H,log=log,sec=time.time()-t0),open(OUT+".tmp","w")); os.replace(OUT+".tmp",OUT); print("DONE",acc,f"{time.time()-t0:.0f}s",flush=True)
