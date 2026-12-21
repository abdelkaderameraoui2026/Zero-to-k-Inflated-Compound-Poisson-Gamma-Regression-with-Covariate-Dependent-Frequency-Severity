import numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from lib import *; from hyb import *
from scipy.optimize import minimize
R=pickle.load(open('step2.pkl','rb')); E=pickle.load(open('eval.pkl','rb')); OUT,PRED=pickle.load(open('ml.pkl','rb'))
d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values; tr,te=R['tr'],R['te']; F=feats(d); F['exposure']=e
h=pickle.load(open('hyb1.pkl','rb')); b=R['beta']; muhat=np.exp(X@b)
m=N[tr]>1; Xa,ya,ea=X[tr][m],N[tr][m].astype(float),e[tr][m]
def f(g):
    lam=ea*np.exp(Xa@g); T=1-np.exp(-lam)*(1+lam)
    return -(pois_logpmf(ya,lam)-np.log(T)).sum()
g0=h.g.copy()
r=minimize(f,g0,method='BFGS',options=dict(gtol=1e-7,maxiter=500))
gt=r.x; print('TP converged',r.success,'nobs',m.sum())
# SE from numeric hessian
def hess(g,hh=1e-4):
    d_=len(g);H=np.zeros((d_,d_))
    def gr(g):
        o=np.zeros(d_)
        for i in range(d_):
            ei=np.zeros(d_);ei[i]=1e-6;o[i]=(f(g+ei)-f(g-ei))/2e-6
        return o
    for i in range(d_):
        ei=np.zeros(d_);ei[i]=hh;H[:,i]=(gr(g+ei)-gr(g-ei))/(2*hh)
    return 0.5*(H+H.T)
H=hess(gt); ev=np.linalg.eigvalsh(H); print('min eig',ev.min(),'max',ev.max())
V=np.linalg.pinv(H) if ev.min()<=0 else np.linalg.inv(H); se=np.sqrt(np.abs(np.diag(V)))
se_g=np.sqrt(np.diag(np.linalg.inv(Xa.T@(Xa*(ea*np.exp(Xa@gt))[:,None]))))  # naive Poisson info (reference)
print(np.round(gt[:6],2),np.round(se[:6],2),np.round(h.g[:6],2))
# Gini with gamma_TP in hybrid
W,lam=h.predict_parts(X[te],F.iloc[te],e[te]); lamTP=e[te]*np.exp(X[te]@gt)
ET=W[:,2]*lamTP+1*W[:,1]; g=ET*muhat[te]; Ste,ete=S[te],e[te]
gi=ordered_gini(Ste,g,ete)[0]; print('Gini hyb1 with gamma_TP',gi,'vs',E['M']['Hyb1']['gini'])
ll_te=h.ll(N[te],lamTP,W); print('test ll with TP',ll_te,'vs',OUT['Hyb1']['ll_te'])
pickle.dump(dict(gt=gt,se=se,gini=gi,ll_te=ll_te,minev=ev.min(),conv=r.success,n=int(m.sum())),open('tp.pkl','wb'))
