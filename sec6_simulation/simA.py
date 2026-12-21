import numpy as np, json, os, sys, warnings
from scipy.optimize import minimize
from scipy.special import gammaln
from multiprocessing import Pool
warnings.filterwarnings('ignore')
from core import gen_data
from run import SCN

def cnt_ll(par,X,N,k):
    p=X.shape[1]; g=par[:p]; w=par[p:]
    lam=np.exp(np.clip(X@g,-30,8)); q=1-w.sum()
    if q<=1e-8: return -1e12
    ll_p=N*np.log(lam)-lam-gammaln(N+1)
    pm=np.exp(ll_p)
    pi=q*pm
    msk=N<=k
    pi[msk]+=w[N[msk]]
    return np.sum(np.log(np.maximum(pi,1e-300)))
def sev_ll(par,X,N,S):
    p=X.shape[1]; b=par[:p]; nu=np.exp(par[p])
    pos=N>0; mu=np.exp(X[pos]@b); a=N[pos]*nu; r=nu/mu; s=S[pos]
    return np.sum(a*np.log(r)-gammaln(a)+(a-1)*np.log(s)-r*s)
def num_hess(f,x,h=1e-4):
    n=len(x); H=np.zeros((n,n)); 
    for i in range(n):
        for j in range(i,n):
            ei=np.zeros(n);ej=np.zeros(n);ei[i]=h;ej[j]=h
            H[i,j]=H[j,i]=(f(x+ei+ej)-f(x+ei-ej)-f(x-ei+ej)+f(x-ei-ej))/(4*h*h)
    return H
def fitA(X,S,N,k):
    m,p=X.shape
    f=lambda par:-cnt_ll(par,X,N,k)/m
    x0=np.r_[0,np.zeros(p-1),np.full(k+1,0.01)]
    bd=[(-8,5)]*p+[(0,0.98)]*(k+1)
    r=minimize(f,x0,method='L-BFGS-B',bounds=bd,options=dict(maxiter=500,ftol=1e-13,gtol=1e-9))
    th1=r.x
    fs=lambda par:-sev_ll(par,X,N,S)/m
    r2=minimize(fs,np.r_[1,np.zeros(p-1),np.log(2)],method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-13,gtol=1e-9))
    th2=r2.x
    # SE
    se=np.full(2*p+1+k+1,np.nan); ok=bool(np.all(th1[p:]>1e-5))
    try:
        V1=np.linalg.inv(-num_hess(lambda z:cnt_ll(z,X,N,k),th1,1e-4)) ; V2=np.linalg.inv(-num_hess(lambda z:sev_ll(z,X,N,S),th2,1e-4))
        # nu = exp(par): delta method
        se1=np.sqrt(np.diag(V1)); se2=np.sqrt(np.diag(V2)); se2[p]=se2[p]*np.exp(th2[p])
        se=np.r_[se1[:p],se2[:p],se2[p],se1[p:]]
    except Exception: ok=False
    th=np.r_[th1[:p],th2[:p],np.exp(th2[p]),th1[p:]]
    return th,se,ok

def job(a):
    name,m,r0,r1=a; cfg=SCN[name]; out=[]
    for r in range(r0,r1):
        rng=np.random.default_rng([20261219,cfg['id'],m,r])
        X,S,N=gen_data(rng,m,cfg['gam'],cfg['bet'],cfg['nu'],cfg['w'])
        th,se,ok=fitA(X,S,N.astype(int),cfg['k'])
        out.append(dict(rep=r,th=th.tolist(),se=se.tolist(),pd=ok and bool(np.all(np.isfinite(se)))))
    return name,m,out
if __name__=="__main__":
    R=int(sys.argv[1]); only=sys.argv[2].split(',')
    os.makedirs('resultsA',exist_ok=True)
    tasks=[(n,m,r0,min(r0+25,R)) for r0 in range(0,R,25) for n in only for m in SCN[n]['sizes']]
    with Pool(2) as pool:
        for name,m,out in pool.imap(job,tasks):
            with open(f'resultsA/{name}_{m}.jsonl','a') as f:
                for o in out: f.write(json.dumps(o)+'\n')
            print(name,m,len(out),flush=True)
