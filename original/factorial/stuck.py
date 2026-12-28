# post hoc: seeds stuck in very short answers (rule from PREREG_mb: mean length under 60 tokens at updates 8 to 12), one-switch experiment
import json,numpy as np
from scipy import stats
R="results/"; S=list(range(401,417)); D={(g,a,s):json.load(open(f"{R}{g}_{a}_{s}.json")) for g in("adapter","merged") for a in("dr","r24") for s in S}
ln=lambda d:np.mean([e["len"] for e in d["log"] if 8<=e["s"]<=12]); st={k:ln(d) for k,d in D.items()}
for g in("adapter","merged"):
    for a in("dr","r24"): print(g,a,[(s,round(st[g,a,s]),round(100*D[g,a,s]["acc"]["40"])) for s in S if st[g,a,s]<60])
bad={s for (g,a,s),v in st.items() if v<60}; ok=[s for s in S if s not in bad]; print("any cell stuck",sorted(bad),"left",len(ok))
Y=lambda g,a:np.array([100*D[g,a,s]["acc"]["40"] for s in ok]); ci=lambda x:"%+.2f [%.2f, %.2f]"%(x.mean(),*stats.t.interval(.95,len(x)-1,x.mean(),stats.sem(x)))
A=Y("adapter","r24")-Y("adapter","dr"); B=Y("merged","r24")-Y("merged","dr"); print("with",ci(A),"without",ci(B),"phantom",ci(A-B))
