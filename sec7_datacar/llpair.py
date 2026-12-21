import sys; sys.argv=['x','const']
import numpy as np, pickle
import ex1; ex1.INIT='const'
from ex1 import *
import ex2
E1,_=pickle.load(open('ex1c.pkl','rb')); E2a,_=pickle.load(open('ex2_-1_1.pkl','rb')); E2b,_=pickle.load(open('ex2_0_2.pkl','rb')); E2={**E2a,**E2b}
rng=np.random.default_rng(7); n=len(te); idx=[rng.integers(0,n,n) for _ in range(1000)]
ll1={}
for k in (-1,0,1,2):
    o=E1[f'A{k}']; m=ex1.fit_count(k,o['depth'],o['lr'],tr,rounds=o['rounds']); EN,lam,_=pred_count(m,te)
    pi,_,_=parts(N[te],lam,m['w']); ll1[k]=np.log(pi)
ll2={}
for k in (-1,0,1,2):
    o=E2[f'EM{k}']; m=ex2.EMB(k,o['depth'],o['lr']).fit(tr,None,iters=o['iters']); _,info=m.predict(te); ll2[k]=info['llv']
def dif(L,a,b):
    x=L[a]-L[b]; s=x.sum(); bs=np.array([x[i].sum() for i in idx]); return float(s),float(np.quantile(bs,.025)),float(np.quantile(bs,.975)),float(x.mean()/x.std(ddof=1)*np.sqrt(len(x)))
res={}
for nm,L in (('A',ll1),('B',ll2)):
    res[nm]={'tot':{k:float(L[k].sum()) for k in L}}
    for a,b in ((0,-1),(1,-1),(2,-1),(1,0),(2,1)): res[nm][(a,b)]=dif(L,a,b); print(nm,a,b,np.round(res[nm][(a,b)],2))
    print(nm,res[nm]['tot'])
pickle.dump(res,open('llpair.pkl','wb'))
