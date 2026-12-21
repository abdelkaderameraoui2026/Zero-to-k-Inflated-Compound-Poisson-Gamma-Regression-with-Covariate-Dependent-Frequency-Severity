import numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from lib import *
R=pickle.load(open('step2.pkl','rb')); E=pickle.load(open('eval.pkl','rb'))
O1,P1=pickle.load(open('ex1c.pkl','rb')); O1g,P1g=pickle.load(open('ex1.pkl','rb'))
O2a,P2a=pickle.load(open('ex2_-1_1.pkl','rb')); O2b,P2b=pickle.load(open('ex2_0_2.pkl','rb')); O2={**O2a,**O2b}; P2={**P2a,**P2b}
d=load(); S=d.claimcst0.values; e=d.exposure.values; te=R['te']; Ste,ete=S[te],e[te]; n=len(te)
rng=np.random.default_rng(7); idx=[rng.integers(0,n,n) for _ in range(1000)]
G={'Tweedie XGBoost (reg:tweedie)':E['G']['TweedieXGB'],'Tweedie GLM':E['G']['Tweedie GLM'],'Z1IPG GLM':E['G']['Z1IPG'],'Hybrid k=1 (Sec.7)':E['G']['Hyb1']}
for k,nm in ((-1,'XGB-CPG (A)'),(0,'XGB-Z0IPG (A)'),(1,'XGB-Z1IPG (A)'),(2,'XGB-Z2IPG (A)')): G[nm]=P1[f'A{k}']
G['XGB-Z1IPG (A), GLM start']=P1g['A1']; G['XGB-CPG (A), GLM start']=P1g['A-1']
for k,nm in ((-1,'EM-Tweedie (B)'),(0,'EM-Z0IPG (B)'),(1,'EM-XGBoost Z1IPG (B)'),(2,'EM-XGBoost Z2IPG (B)')): G[nm]=P2[f'EM{k}']
M={k:metrics(Ste,g,ete) for k,g in G.items()}
gb={k:np.array([ordered_gini(Ste[i],g[i],ete[i])[0] for i in idx]) for k,g in G.items()}
for k in G: M[k]['gini_se']=float(gb[k].std(ddof=1))
def pair(a,b):
    dd=gb[a]-gb[b]; return float(M[a]['gini']-M[b]['gini']),float(np.quantile(dd,.025)),float(np.quantile(dd,.975))
PR=[('XGB-Z1IPG (A)','Tweedie XGBoost (reg:tweedie)'),('XGB-Z1IPG (A)','XGB-CPG (A)'),('XGB-Z0IPG (A)','XGB-CPG (A)'),('XGB-Z2IPG (A)','XGB-Z1IPG (A)'),
    ('XGB-CPG (A)','Tweedie XGBoost (reg:tweedie)'),('XGB-Z1IPG (A)','Z1IPG GLM'),('XGB-Z1IPG (A)','Hybrid k=1 (Sec.7)'),
    ('EM-XGBoost Z1IPG (B)','EM-Tweedie (B)'),('EM-Z0IPG (B)','EM-Tweedie (B)'),('EM-XGBoost Z2IPG (B)','EM-XGBoost Z1IPG (B)'),
    ('EM-XGBoost Z1IPG (B)','Tweedie XGBoost (reg:tweedie)'),('EM-Tweedie (B)','Tweedie XGBoost (reg:tweedie)'),('EM-XGBoost Z1IPG (B)','XGB-Z1IPG (A)'),('EM-XGBoost Z1IPG (B)','Hybrid k=1 (Sec.7)')]
pairs={p:pair(*p) for p in PR}
for k in G: print(f'{k:36s}',{a:round(b,4) for a,b in M[k].items()})
for p,v in pairs.items(): print(p,[round(100*x,2) for x in v])
pickle.dump(dict(M=M,pairs=pairs,G=G,gb=gb,O1=O1,O1g=O1g,O2=O2),open('eval2.pkl','wb'))
