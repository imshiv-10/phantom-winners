# round 43: GRAD=merged takes the gradient from the merged weights that wrote the answers (GRAD=adapter: as in round 37)
# usage: train37.py ARM LR SEED EVALSET UPDATES OUT ; one run on one card. from round33_open/train7.py: sign fix, spaced/consec/maj/base arms, greedy scores, kept adapters
import sys,os,json,math,time,re,torch,torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM,LogitsProcessor,LogitsProcessorList
from peft import LoraConfig,get_peft_model
ARM,LR,SEED,EV,UP,OUT=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),sys.argv[6]
TEST="TESTRUN" in os.environ; assert ARM in("base","spaced","consec","g8","right","maj") and EV in("tune","fresh"); B,K,CAP,EVK=(4,2,48,2) if TEST else (32,8,512,4); LAM=float(os.environ.get("LAM","0.3")); SM=int(os.environ.get("TRY","1"))>1; DEV="cuda" if torch.cuda.is_available() else "mps"   # open integer answers (MATH)

if DEV=="cuda": torch.cuda.set_per_process_memory_fraction(float(os.environ.get("FRAC","0.44")))
M=os.environ["RL_MODEL"]; tok=AutoTokenizer.from_pretrained(M,padding_side="left"); PAD=tok.convert_tokens_to_ids("<|endoftext|>"); EOS={tok.eos_token_id,PAD}
TX=lambda t:tok(t,add_special_tokens=False)["input_ids"]; SYM=[*"0123456789}","{","{-"]; AL=[TX(c) for c in SYM]; assert all(len(x)==1 for x in AL); AL=[x[0] for x in AL]; assert len(set(AL))==13
SUF=TX("\n\nFinal answer: \\boxed{"); assert SUF[-1]==AL[11]; SUF=SUF[:-1]   # the answer starts with its sign symbol "{" or "{-"
LT=torch.tensor(AL).to(DEV); END=10; ML=7; SYS="Please reason step by step briefly. The final answer is an integer."; aenc=lambda t:[12 if t[0]=="-" else 11]+[int(c) for c in t.lstrip("-")]+[END]
for t in ("-307","12","0"): assert TX("\n\nFinal answer: \\boxed{"+t+"}")==SUF+[AL[v] for v in aenc(t)]   # same symbols as natural writing
raw=[json.loads(l) for l in open(os.environ["MATHF"])]; TR=[d for d in raw if d["split"]=="train"]; E_=[d for d in raw if d["split"]==EV]; assert len(E_)==(300 if EV=="tune" else 600) and len(TR)>=B*UP; E_=E_[:6] if TEST else E_
for d in raw: d["a"]=aenc(d["a"]); assert len(d["a"])<=ML
order=torch.randperm(len(TR),generator=torch.Generator().manual_seed(SEED)).tolist()
enc=lambda d:tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":d["q"]}],tokenize=True,add_generation_prompt=True,return_dict=False)
load=lambda:AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,attn_implementation="sdpa").to(DEV).eval()
gen=load().requires_grad_(False); torch.manual_seed(SEED); net=get_peft_model(load(),LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM")).eval()
P=[p for p in net.parameters() if p.requires_grad]
for p in P: p.data=p.data.float()
opt=torch.optim.Adam(P,lr=LR); gm=dict(gen.named_modules()); PAIR=[(gm[n[len("base_model.model."):]],m) for n,m in net.named_modules() if hasattr(m,"lora_A") and hasattr(m,"base_layer")]; assert len(PAIR)==7*gen.config.num_hidden_layers
GRAD=os.environ["GRAD"]; assert GRAD in("adapter","merged") and (GRAD=="adapter" or ARM in("g8","maj"))
if GRAD=="merged":
    for g,_ in PAIR: g.weight.requires_grad_(True)
@torch.no_grad()
def pull():   # chain rule from the merged weight to the adapter, in fp32, after every backward
    for g,m in PAIR:
        A,B_,q=m.lora_A["default"].weight,m.lora_B["default"].weight,m.scaling["default"]; G=g.weight.grad.float(); a,b=q*(B_.T@G),q*(G@A.T); g.weight.grad=None
        A.grad=a if A.grad is None else A.grad+a; B_.grad=b if B_.grad is None else B_.grad+b
@torch.no_grad()
def sync():
    for g,m in PAIR: g.weight.copy_((m.base_layer.weight.float()+m.scaling["default"]*(m.lora_B["default"].weight@m.lora_A["default"].weight)).to(g.weight.dtype))
@torch.no_grad()
def think(ids,seed,bs=128,sample=True):   # one sampled thought per prompt, in the order given; the stop token is part of the thought
    bs=bs//2 if SM else bs; torch.manual_seed(seed); od=sorted(range(len(ids)),key=lambda i:len(ids[i])); out=[None]*len(ids)
    for j in range(0,len(ids),bs):
        c=od[j:j+bs]; L=max(len(ids[i]) for i in c); x=torch.tensor([[PAD]*(L-len(ids[i]))+ids[i] for i in c]).to(DEV); m=torch.tensor([[0]*(L-len(ids[i]))+[1]*len(ids[i]) for i in c]).to(DEV)
        o=gen.generate(input_ids=x,attention_mask=m,**(dict(do_sample=True,temperature=1.,top_p=1.,top_k=0) if sample else dict(do_sample=False)),repetition_penalty=1.,max_new_tokens=CAP,pad_token_id=PAD)[:,L:].tolist()
        for i,r in zip(c,o): k=next((t for t,v in enumerate(r) if v in EOS),None); out[i]=r if k is None else r[:k+1]
    return out
def batches(ids,zs,a,mb):   # question + thought + suffix + answer without its last symbol
    od=sorted(range(len(zs)),key=lambda i:len(ids[i])+len(zs[i]))
    for j in range(0,len(od),mb):
        c=od[j:j+mb]; S=[ids[i]+zs[i]+SUF+[AL[v] for v in a[i][:-1]] for i in c]; L=max(map(len,S)); yield c,S,torch.tensor([s+[PAD]*(L-len(s)) for s in S]).to(DEV)   # right padding, causal mask only
BAN=torch.zeros(2,13,dtype=torch.bool); BAN[0,:11]=True; BAN[1,11:]=True; BAN=BAN.to(DEV)   # first symbol: a sign; later: digits or the closing brace
def adist(h,W,n): return F.linear(h,W[LT]).float().masked_fill(BAN[(torch.arange(n)>0).long().to(DEV)],-1e9).log_softmax(-1)
def alogp(h,W,s,ai): return adist(h[len(s)-len(ai):len(s)],W,len(ai))[torch.arange(len(ai)),torch.tensor(ai)]   # h: states of one sequence s
@torch.no_grad()
def prob(ids,zs,a):          # p(whole answer a_i | question, thought), answers limited to digits, minus and the closing brace
    out=torch.zeros(len(zs)); W=gen.lm_head.weight
    for c,S,x in batches(ids,zs,a,48):
        h=gen.model(input_ids=x).last_hidden_state
        for r,i in enumerate(c): out[i]=alogp(h[r],W,S[r],a[i]).sum().exp()
    return out
class Only(LogitsProcessor):
    def __init__(self,L): self.L=L
    def __call__(self,x,l): t=LT[11:] if x.shape[1]==self.L else LT[:11]; m=torch.full_like(l,-1e30); m[:,t]=l[:,t]; return m
@torch.no_grad()
def answer(ids,zs,seed,bs=64):   # sample one answer per thought
    torch.manual_seed(seed); out=[None]*len(zs); inv={t:k for k,t in enumerate(AL)}; od=sorted(range(len(zs)),key=lambda i:len(ids[i])+len(zs[i]))
    for j in range(0,len(od),bs):
        c=od[j:j+bs]; S=[ids[i]+zs[i]+SUF for i in c]; L=max(map(len,S)); x=torch.tensor([[PAD]*(L-len(v))+v for v in S]).to(DEV); m=torch.tensor([[0]*(L-len(v))+[1]*len(v) for v in S]).to(DEV)
        o=gen.generate(input_ids=x,attention_mask=m,do_sample=True,temperature=1.,top_p=1.,top_k=0,repetition_penalty=1.,max_new_tokens=ML,pad_token_id=PAD,eos_token_id=AL[END],logits_processor=LogitsProcessorList([Only(L)]))[:,L:].tolist()
        for i,r in zip(c,o): v=[inv[t] for t in r if t!=PAD]; out[i]=v[:v.index(END)+1] if END in v else v
    return out
def step(ids,zs,a,cz,ca):     # ascend sum_i cz_i log p(z_i) + ca_i log p(a_i | z_i)
    opt.zero_grad()
    for c,S,x in batches(ids,zs,a,2):
        if GRAD=="merged": h=gen.model(input_ids=x,use_cache=False).last_hidden_state
        else:
            with torch.autocast(DEV,dtype=torch.bfloat16): h=net.base_model.model.model(input_ids=x).last_hidden_state
        loss=0.; W=net.base_model.model.lm_head.weight
        hs=torch.cat([h[r,len(ids[i])-1:len(ids[i])+len(zs[i])-1] for r,i in enumerate(c)]); t=torch.tensor([v for i in c for v in zs[i]]).to(DEV); w=torch.tensor([cz[i] for i in c for _ in zs[i]]).to(DEV)
        loss=(w*F.cross_entropy(F.linear(hs,W).float(),t,reduction="none")).sum()
        for r,i in enumerate(c): loss=loss-ca[i]*alogp(h[r],W,S[r],a[i]).sum()
        loss.backward()
        if GRAD=="merged": pull()
    n=math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in P)); assert math.isfinite(n); opt.step(); sync(); return n
@torch.no_grad()
def states(ids,zs,a):   # the round-start model's own states for a batch, taken before any step of the round (exact weights, no merging)
    out=[None]*len(zs)
    for c,S,x in batches(ids,zs,a,8):
        with torch.autocast(DEV,dtype=torch.bfloat16): h=net.base_model.model.model(input_ids=x).last_hidden_state
        for r,i in enumerate(c): out[i]=h[r,:len(S[r])].clone()
    return out
def pos(ref,ids,zs,a,R):   # one step of: right tries' log p minus LAM x KL(round-start model || model) on every token
    opt.zero_grad(); W=net.base_model.model.lm_head.weight; V=W; kl=0.; nb=len(zs)
    for c,S,x in batches(ids,zs,a,2):
        with torch.autocast(DEV,dtype=torch.bfloat16): h=net.base_model.model.model(input_ids=x).last_hidden_state
        d=h.detach().requires_grad_()
        for r,i in enumerate(c):
            q,e=len(ids[i])-1,len(ids[i])+len(zs[i])-1; t=torch.tensor(zs[i]).to(DEV)
            for u in range(q,e,128):   # pieces, so the full vocabulary fits in memory
                v=min(e,u+128); l=F.linear(d[r,u:v],W).float().log_softmax(-1); o=F.linear(ref[i][u:v],V).float().log_softmax(-1); k=(o.exp()*(o-l)).sum(); kl+=k.item()
                ((LAM*k-R[i]*l.gather(1,t[u-q:v-q,None]).sum())/nb).backward()
            n=len(a[i]); z=len(S[r]); l=adist(d[r,z-n:z],W,n); o=adist(ref[i][z-n:z],V,n); k=(o.exp()*(o-l)).sum(); kl+=k.item()
            ((LAM*k-R[i]*l[torch.arange(n),torch.tensor(a[i])].sum())/nb).backward()
        h.backward(d.grad)
    n=math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in P)); assert math.isfinite(n); opt.step(); return n,kl/nb
def read(t):   # the integer the text itself gives: the last box (whole content must be one integer), else the last plain integer
    t=t.replace("\u2212","-").replace("\\!","").replace("\\$","").replace("$",""); t=re.sub(r"(?<=\d),(?=\d{3}(?!\d))","",t); b=re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}",t)
    if b: v=re.sub(r"\\text\{[^}]*\}|\^\{?\\circ\}?|\\%|\\,|\s","",b[-1]); return str(int(v)) if re.fullmatch(r"-?\d+",v) else ""
    n=re.findall(r"(?<![\w./])-?\d+(?![\w/]|\.\d)",t); return str(int(n[-1])) if n else ""
for t,v in (("\\boxed{1/2}",""),("\\boxed{- 5}","-5"),("\\boxed{12^\\circ}","12"),("\\boxed{1,200}","1200"),("\\boxed{\\frac{1}{2}}",""),("so x is 7.","7"),("3 then \\boxed{4\\text{ cm}}","4"),("half: 1/2","")): assert read(t)==v,(t,read(t))
def evaluate():
    r={}
    for name,n in (("sampled",EVK),("greedy",1)):
        ids=[enc(d) for d in E_ for _ in range(n)]; ans=[d["a"] for d in E_ for _ in range(n)]; z=think(ids,777,150,name=="sampled"); p=prob(ids,z,ans)
        rd=torch.tensor([float(read(tok.decode(v,skip_special_tokens=True))=="".join(SYM[c] for c in a[:-1]).lstrip("{")) for v,a in zip(z,ans)])
        r[name]=dict(p=p.mean().item(),read=rd.mean().item(),len=sum(map(len,z))/len(z),cap=sum(v[-1] not in EOS for v in z)/len(z),per_p=[round(v,4) for v in p.view(-1,n).mean(1).tolist()],per_read=[round(v,4) for v in rd.view(-1,n).mean(1).tolist()])
    return r
sync(); t0=time.time(); log=[]; res=dict(grad=GRAD,arm=ARM,lr=LR,lam=LAM,seed=SEED,ev=EV,up=UP); real=toks=0; buf={}
if ARM=="base": UP=0
for s in range(UP):
    ts=time.time(); D=[TR[i] for i in order[s*B:(s+1)*B]]; assert len(D)==B; ids=[enc(d) for d in D]; ans=[d["a"] for d in D]; sd=SEED*100000+s*10; x={}
    if ARM in("spaced","consec"):   # one checked try per question, reused; slots open after rounds 6 and 2 for both arms
        z=think(ids,sd); a=answer(ids,z,sd+2); R=[float(u==v) for u,v in zip(a,ans)]; toks+=sum(map(len,z)); real+=B; acc=sum(R)/B; buf[s]=(ids,z,a,R); buf.pop(s-7,None); g=[]
        lags=[(l if ARM=="spaced" else 0) for l in (6,2) if s>=l]+[0]
        F0={l:states(*buf[s-l][:3]) for l in set(lags)}
        for l in lags: g.append(pos(F0[l],*buf[s-l]))
        sync(); n=g[-1][0]; x=dict(lags=lags,kl=[round(v[1],3) for v in g])
    elif ARM in("g8","maj"):   # Dr.GRPO: 8 tries, reward minus group mean; maj: reward = agrees with the group's own most common answer, no key
        I=[i for i in ids for _ in range(K)]; Z=think(I,sd+1); a=answer(I,Z,sd+2); toks+=sum(map(len,Z)); real+=B*K*(ARM=="g8"); T=[]
        for b in range(B): g=[tuple(v) for v in a[b*K:b*K+K]]; T+=[ans[b] if ARM=="g8" else list(max(g,key=g.count))]*K
        R=torch.tensor([float(u==v) for u,v in zip(a,T)]).view(B,K); c=((R-R.mean(1,keepdim=True))/(B*K)).flatten().tolist(); n=step(I,Z,a,c,c); acc=R.mean().item()   # maj: agreement with its own majority; the key is never read
    else:   # right: 8 fresh thoughts on each confirmed question, rewarded by their chance of the confirmed answer
        z=think(ids,sd); a=answer(ids,z,sd+2); R=[float(u==v) for u,v in zip(a,ans)]; toks+=sum(map(len,z)); real+=B; acc=sum(R)/B; J=[b for b in range(B) if R[b]]; n=0.
        if J:
            I=[ids[b] for b in J for _ in range(K)]; A=[a[b] for b in J for _ in range(K)]; Z=think(I,sd+1); toks+=sum(map(len,Z)); u=prob(I,Z,A).view(-1,K); uc=u-(u.sum(1,keepdim=True)-u)/(K-1); n=step(I,Z,A,(uc/(B*K)).flatten().tolist(),(u/(B*K)).flatten().tolist())
    log.append(dict(s=s,acc=acc,gn=n,sec=time.time()-ts,**x)); print(s,f"acc {acc:.3f} gn {n:.3g} {time.time()-ts:.1f}s mem {torch.cuda.max_memory_allocated()/1e9 if DEV=='cuda' else 0:.1f}GB",x,flush=True)
if UP: torch.save([p.detach().half().cpu() for p in P],OUT[:-5]+".pt")
if DEV=="cuda": torch.cuda.empty_cache()
res["end"]=evaluate(); res.update(log=log,real=real,tokens=toks,sec=time.time()-t0); json.dump(res,open(OUT+".tmp","w")); os.replace(OUT+".tmp",OUT)
e=res["end"]; print(f"DONE sampled {e['sampled']['p']:.4f} greedy {e['greedy']['p']:.4f} read {e['greedy']['read']:.4f} len {e['sampled']['len']:.0f} {res['sec']:.0f}s",flush=True)
