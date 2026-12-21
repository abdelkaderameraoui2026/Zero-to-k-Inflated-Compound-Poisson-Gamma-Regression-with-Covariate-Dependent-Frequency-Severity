import numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from lib import *
R=pickle.load(open('step2.pkl','rb')); E=pickle.load(open('eval.pkl','rb'))
d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values; tr,te=R['tr'],R['te']
Xe=np.column_stack([X,np.log(e)]); one=np.ones(len(d)); b=R['beta']; muhat=np.exp(X@b)
Ste,ete=S[te],e[te]; n=len(te)
rng=np.random.default_rng(7); idx=[rng.integers(0,n,n) for _ in range(1000)]
ex={}
for nm,kind,k in (('Poisson (free log e)','pois',None),('NB2 (free log e)','nb2',None),('Z1IPG (free log e)','z',1)):
    f=Freq(kind,Xe[tr],N[tr],one[tr],k); th,ll=f.fit(); g=f.mean(th,Xe[te],one[te])*muhat[te]
    gb=np.array([ordered_gini(Ste[i],g[i],ete[i])[0] for i in idx])
    m=metrics(Ste,g,ete); m['gini_se']=float(gb.std(ddof=1)); ex[nm]=dict(M=m,gb=gb,g=g)
    ref=E['gb']['Z1IPG']; dd=gb-ref; w=E['gb']['Tweedie GLM']; d2=gb-w
    print(nm,{a:round(c,4) for a,c in m.items()},'vs Z1IPG(offset) diff',round(100*(m['gini']-E['M']['Z1IPG']['gini']),2),np.round(100*np.quantile(dd,[.025,.975]),2),'vs TweedieGLM',round(100*(m['gini']-E['M']['Tweedie GLM']['gini']),2),np.round(100*np.quantile(d2,[.025,.975]),2))
E['ex']=ex; pickle.dump(E,open('eval.pkl','wb'))
