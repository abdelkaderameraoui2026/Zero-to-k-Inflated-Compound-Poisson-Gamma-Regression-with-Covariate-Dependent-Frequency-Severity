import numpy as np, sys, json
from scipy.optimize import minimize, brentq
from scipy.stats import chi2
from scipy.special import gammaln
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from core import gen_data
G=np.array([-2.78,0.5,-0.3]); B=np.array([7.6,0.2,-0.1]); NU=2.5
def nll(th,X,N,lf):
    g=th[:3]; w=th[3:]; q=1-w.sum()
    eta=X@g; lam=np.exp(eta)
    lp=N*eta-lam-lf  # log Poisson
    p=np.exp(lp)
    pi=q*p; pi[N==0]+=w[0]; pi[N==1]+=w[1]
    ll=np.log(pi).sum()
    # gradient
    r=q*p/pi
    dg=X.T@(r*(N-lam))
    dw=np.array([((N==0)/pi).sum(),((N==1)/pi).sum()])-(p/pi).sum()
    return -ll, -np.r_[dg,dw]
def fit0(X,N):
    g=np.array([np.log(N.mean()),0,0.])
    for _ in range(50):
        lam=np.exp(X@g); gr=X.T@(N-lam); H=(X*lam[:,None]).T@X
        st=np.linalg.solve(H,gr); g+=st
        if np.abs(st).max()<1e-10: break
    lam=np.exp(X@g); lf=gammaln(N+1)
    return g,(N*np.log(lam)-lam-lf).sum()
def fit1(X,N,g0):
    lf=gammaln(N+1); best=None
    for w0 in ([1e-3,1e-3],[0.1,0.01],[0.3,0.02]):
        th0=np.r_[g0,w0]
        r=minimize(nll,th0,args=(X,N,lf),jac=True,method='L-BFGS-B',
                   bounds=[(None,None)]*3+[(0,0.95),(0,0.95)],options=dict(maxiter=2000,ftol=1e-14,gtol=1e-9))
        if best is None or r.fun<best.fun: best=r
    return best
def crit(X,g):
    lam=np.exp(X@g); p0=np.exp(-lam); p1=lam*p0
    Iww=np.array([[ (1/p0-1).sum(), -len(lam)*1.0],[ -len(lam)*1.0, (1/p1-1).sum()]])
    Iwg=np.vstack([((0-lam)[:,None]*X).sum(0), ((1-lam)[:,None]*X).sum(0)])
    Igg=(X*lam[:,None]).T@X
    It=Iww-Iwg@np.linalg.solve(Igg,Iwg.T)
    rho=It[0,1]/np.sqrt(It[0,0]*It[1,1])
    w2=0.25-np.arcsin(rho)/(2*np.pi); w0=0.25+np.arcsin(rho)/(2*np.pi)
    c=brentq(lambda c:0.5*chi2.sf(c,1)+w2*chi2.sf(c,2)-0.05,0.5,20)
    return c,rho,w0
def one(sc,m,rep):
    rng=np.random.default_rng([77,sc,m,rep])
    if sc==0: X,S,N=gen_data(rng,m,G,B,NU,np.zeros(2))
    elif sc==1: X,S,N=gen_data(rng,m,G,B,NU,np.array([.08,.02]))
    else: X,S,N=gen_data(rng,m,G,B,NU,np.zeros(2),kind='nb2',r_nb=4.0)
    g0,l0=fit0(X,N); r=fit1(X,N,g0)
    LR=max(0.0,2*(-r.fun-l0)); c,rho,w0=crit(X,g0)
    return dict(sc=sc,m=m,rep=rep,LR=LR,c=c,rho=rho,varpi0=w0,w=r.x[3:].tolist(),conv=bool(r.success))
if __name__=='__main__':
    sc,m,R=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
    out=open(f'res_{sc}_{m}.jsonl','w')
    for rep in range(R):
        out.write(json.dumps(one(sc,m,rep))+'\n'); out.flush()
