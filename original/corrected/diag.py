import json,os,math,numpy as np
L=lambda p,a,s:json.load(open(f"{p}/{a}_{s}{'_final' if '39' in p else ''}.json")) if os.path.exists(f"{p}/{a}_{s}{'_final' if '39' in p else ''}.json") else None
new,old="gpu/res","../round39_search/gpu/res"
for nm,p,a,S in (("round 39: beta2 .999 + mismatch, dr",old,"drA",range(201,209)),("round 39: same, r24",old,"r24",range(201,209)),("beta2 .999, NO mismatch, dr",new,"drb999",range(301,309)),("beta2 .999, NO mismatch, r24",new,"r24b999",range(301,309)),("beta2 .99, NO mismatch, dr",new,"dr",range(301,309)),("beta2 .99, NO mismatch, r24",new,"r24",range(301,309))):
    D=[d for d in (L(p,a,s) for s in S) if d]; c=np.array([[100*d["acc"][str(u)] for u in (10,20,30,40)] for d in D]); f=c[:,3]-c[:,2]; h=2.365*f.std(ddof=1)/math.sqrt(len(f)) if len(f)>1 else 0
    print(f"{nm:40s} n={len(D)} at 10-40 {c.mean(0).round(1)} change 30->40 {f.mean():+.1f} [{f.mean()-h:.1f}, {f.mean()+h:.1f}] at 40 {c[:,3].round().astype(int).tolist()}")
