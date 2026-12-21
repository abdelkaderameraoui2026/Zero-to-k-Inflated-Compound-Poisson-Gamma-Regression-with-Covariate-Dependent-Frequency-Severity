import numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from lib import *
R=pickle.load(open('step2.pkl','rb')); OUT,PRED=pickle.load(open('ml.pkl','rb'))
O1,P1=pickle.load(open('ex1c.pkl','rb')); PRED['CPGXGB']=P1['A-1']; o=O1['A-1']; OUT['CPGXGB']=dict(depth=o['depth'],lr=o['lr'],rounds=o['rounds'],ll_te=o['ll_te'],ll_tr=o['ll_tr'],sev=O1['sev'])
d=load(); S=d.claimcst0.values; e=d.exposure.values; te=R['te']; Ste,ete=S[te],e[te]
G={'Tweedie GLM':R['tweedie']['gte']}
names={'CPG':'Uninflated CPG','NB2':'NB2','GP':'GP','Hurdle':'Hurdle','ZIPG0':'ZIPG0','Z1IPG':'Z1IPG','Z2IPG':'Z2IPG'}
for k,v in names.items(): G[k]=R['fits'][k]['gte']
for k in ('CPGXGB','PoissonXGB','MultiXGB','Hyb0','Hyb1','Hyb2'): G[k]=PRED[k]
M={k:metrics(Ste,g,ete) for k,g in G.items()}
rng=np.random.default_rng(7); B=1000; n=len(te)
idx=[rng.integers(0,n,n) for _ in range(B)]
gb={k:np.array([ordered_gini(Ste[i],g[i],ete[i])[0] for i in idx]) for k,g in G.items()}
for k in G:
    M[k]['gini_se']=float(gb[k].std(ddof=1)); 
    # also RMSE, dev bootstrap SE
M_se={}
def pair(a,b): 
    dd=gb[a]-gb[b]; return float(M[a]['gini']-M[b]['gini']), float(np.quantile(dd,.025)), float(np.quantile(dd,.975))
pairs={}
for a,b in (('Hyb1','CPGXGB'),('Hyb1','PoissonXGB'),('Hyb1','MultiXGB'),('Hyb1','Hyb0'),('Hyb2','Hyb1'),('Z1IPG','Tweedie GLM'),('Z1IPG','NB2'),('Z1IPG','CPG'),('PoissonXGB','CPGXGB'),('Hyb1','Z1IPG'),('CPGXGB','Tweedie GLM'),('NB2','Tweedie GLM')):
    pairs[(a,b)]=pair(a,b); print(a,b,np.round(pairs[(a,b)],2) if False else [round(100*x,2) for x in pairs[(a,b)]])
for k in G: print(f'{k:14s}',{a:round(b,4) for a,b in M[k].items()})
# Lorenz curves on common grid
grid=np.linspace(0,1,101)
def lc(g,i=None):
    i=np.arange(n) if i is None else i
    _,cb,cs=ordered_gini(Ste[i],g[i],ete[i]); return np.interp(grid,cb,cs)
curves={k:lc(G[k]) for k in ('CPGXGB','PoissonXGB','Hyb0','Hyb1','Hyb2')}
diff_b=np.array([lc(G['CPGXGB'],i)-lc(G['Hyb1'],i) for i in idx[:500]])
pickle.dump(dict(M=M,pairs=pairs,grid=grid,curves=curves,diff_b=diff_b,gb={k:v for k,v in gb.items()},G=G),open('eval.pkl','wb'))
d1=curves['CPGXGB']-curves['Hyb1']; print('Lorenz diff Tw-Hyb1 min/max',d1.min(),d1.max(),'frac>0',(d1[1:-1]>0).mean())
lo=np.quantile(diff_b,.025,axis=0); print('band lower>0 fraction',(lo[1:-1]>0).mean())
