# trainer bias ratio and its 95% Fieller interval (Section 5). usage: python fieller.py
import json,numpy as np
from scipy import stats
Y=lambda g,a:np.array([100*json.load(open(f"factorial/results/{g}_{a}_{s}.json"))["acc"]["40"] for s in range(401,417)])
l=Y("adapter","r24")-Y("adapter","dr"); p=l-(Y("merged","r24")-Y("merged","dr")); n=16; t=stats.t.ppf(.975,n-1); a,b=p.mean(),l.mean(); va,vb,c=p.var(ddof=1)/n,l.var(ddof=1)/n,np.cov(p,l)[0,1]/n
print("rho",round(a/b,3),"interval",np.sort(np.roots([b*b-t*t*vb,-2*(a*b-t*t*c),a*a-t*t*va])).round(3))
