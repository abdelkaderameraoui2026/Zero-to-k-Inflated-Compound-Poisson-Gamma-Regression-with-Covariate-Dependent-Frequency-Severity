import numpy as np, pickle
from lib import *
from scipy.optimize import minimize
R=pickle.load(open('step2.pkl','rb'))
d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values
tr,te=R['tr'],R['te']; Xtr,Xte=X[tr],X[te]; ntr=len(tr); b=R['beta']
y=(N[tr]>0).astype(float)
def f(g):
    lam=e[tr]*np.exp(Xtr@g); return -(y*np.log(-np.expm1(-lam))-(1-y)*lam).sum()/ntr
def gr(g):
    lam=e[tr]*np.exp(Xtr@g); r=y*lam*np.exp(-lam)/(-np.expm1(-lam))-(1-y)*lam
    return -(r[:,None]*Xtr).sum(0)/ntr
g0=R['fits']['CPG']['th']
r1=minimize(f,g0,jac=gr,method='L-BFGS-B',options=dict(maxiter=3000,ftol=1e-15,gtol=1e-9))
pos=N[tr]>0
def f2(g):
    lam=e[tr][pos]*np.exp(Xtr[pos]@g); return -(pois_logpmf(N[tr][pos].astype(float),lam)-np.log(-np.expm1(-lam))).sum()/pos.sum()
def gr2(g):
    lam=e[tr][pos]*np.exp(Xtr[pos]@g); n=N[tr][pos]; r=n-lam-lam*np.exp(-lam)/(-np.expm1(-lam))
    return -(r[:,None]*Xtr[pos]).sum(0)/pos.sum()
r2=minimize(f2,g0,jac=gr2,method='L-BFGS-B',options=dict(maxiter=3000,ftol=1e-15,gtol=1e-9))
th_h=np.r_[r1.x,r2.x]
hf=Freq('hurdle',Xtr,N[tr],e[tr]); ll_h=hf.loglik(th_h); ht=Freq('hurdle',Xte,N[te],e[te]); llte=ht.loglik(th_h)
gte=hf.mean(th_h,Xte,e[te])*np.exp(Xte@b)
print('hurdle',ll_h,llte, 'CPG',R['fits']['CPG']['ll'])
R['fits']['Hurdle'].update(th=th_h,ll=ll_h,llte=llte,aic=-2*ll_h+80,bic=-2*ll_h+40*np.log(ntr),gte=gte)
# refined profile for w1
f1=Freq('z',Xtr,N[tr],e[tr],1); th1=R['fits']['Z1IPG']['th']; llmax=R['fits']['Z1IPG']['ll']
grid=np.linspace(0.005,0.0175,64); vals=[f1.fit(th1,free={21:v})[1] for v in grid]
vals=np.array(vals); ok=grid[2*(llmax-vals)<=3.841]; print('w1 CI',ok.min(),ok.max()); R['prof']['w1']=(grid,vals)
grid=np.linspace(0.2,0.65,76); vals=np.array([f1.fit(th1,free={20:v})[1] for v in grid]); ok=grid[2*(llmax-vals)<=3.841]; print('w0 CI',ok.min(),ok.max()); R['prof']['w0']=(grid,vals)
# exposure diagnostic: free log e coefficient
Xe=np.column_stack([X,np.log(e)]); one=np.ones(len(d)); diag={}
for nm,kind,k in (('Poisson','pois',None),('NB2','nb2',None),('ZIPG0','z',0),('Z1IPG','z',1)):
    ftr=Freq(kind,Xe[tr],N[tr],one[tr],k); t,ll=ftr.fit(); fte=Freq(kind,Xe[te],N[te],one[te],k)
    diag[nm]=dict(ll=ll,llte=fte.loglik(t),df=len(t),loge=t[20],w=t[21:] if kind=='z' else None,aic=-2*ll+2*len(t),bic=-2*ll+len(t)*np.log(ntr))
    print(nm,diag[nm])
R['diag']=diag
pickle.dump(R,open('step2.pkl','wb'))
