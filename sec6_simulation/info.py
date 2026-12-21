import numpy as np
from scipy.special import gammaln, digamma, polygamma
from numpy.polynomial.legendre import leggauss
from core import SchemeB

def design(nx=24, px=0.5):
    z, wz = leggauss(nx)
    x1 = 0.5*(z+1); w1 = 0.5*wz
    X=[];W=[]
    for x2,w2 in ((0.0,1-px),(1.0,px)):
        for a,b in zip(x1,w1):
            X.append([1.0,a,x2]); W.append(b*w2)
    return np.array(X), np.array(W)

def info_B(gam,bet,nu,w,k,M=60,nx=24,ny=700,ylo=-13.0,yhi=6.5,px=0.5):
    Xd,Wd=design(nx,px)
    y=np.linspace(ylo,yhi,ny); dy=y[1]-y[0]
    wy=np.full(ny,dy); wy[0]=wy[-1]=dy/2
    nd=len(Xd)
    X=np.vstack([Xd, np.repeat(Xd,ny,axis=0)])
    S=np.concatenate([np.zeros(nd), np.exp(np.tile(y,nd))])
    mdl=SchemeB(X,S,k,M)
    th=np.r_[gam,bet,nu,w]
    sc=mdl.scores(th)
    g,b,nu_,ww=mdl.unpack(th)
    # weights
    q=1-ww.sum()
    lam0=np.exp(Xd@g)
    pi0=ww[0]+q*np.exp(-lam0)
    wt=np.empty(len(S)); wt[:nd]=Wd*pi0
    lf=mdl._pos_terms(g,b,nu_,ww)[5]
    wc=(Wd[:,None]*wy[None,:]).ravel()
    wt[nd:]=wc*np.exp(lf)*S[nd:]
    tot=wt.sum(); mean=(wt[:,None]*sc).sum(0)
    I=(sc*wt[:,None]).T@sc
    return I,tot,mean

def info_A(gam,bet,nu,w,k,M=60,nx=24,px=0.5):
    Xd,Wd=design(nx,px)
    p=3; d=2*p+1+k+1
    n=np.arange(0,M+1)[:,None]
    I=np.zeros((d,d))
    wv=np.zeros(M+1); wv[:k+1]=w
    q=1-w.sum()
    for x,wx in zip(Xd,Wd):
        lam=np.exp(x@gam); mu=np.exp(x@bet)
        lp=-lam+np.arange(M+1)*np.log(lam)-gammaln(np.arange(M+1)+1)
        pn=np.exp(lp)
        pi=wv+q*pn
        pnm1=np.concatenate([[0.0],pn[:-1]])
        sc=np.zeros((M+1,d))
        sc[:,:p]=(q*(pnm1-pn)/pi*lam)[:,None]*x[None,:]
        for j in range(k+1):
            sc[:,2*p+1+j]=((np.arange(M+1)==j).astype(float)-pn)/pi
        I+=wx*(sc*pi[:,None]).T@sc
        # severity block
        EN=(pi*np.arange(M+1)).sum()
        I[p:2*p,p:2*p]+=wx*nu*EN*np.outer(x,x)
        nn=np.arange(1,M+1)
        I[2*p,2*p]+=wx*(pi[1:]*(nn**2*polygamma(1,nn*nu)-nn/nu)).sum()
    return I

def cr(I,m):
    return np.sqrt(np.diag(np.linalg.inv(I))/m)

if __name__=="__main__":
    gam=np.array([0.2,0.5,-0.3]);bet=np.array([1.0,0.4,-0.2]);nu=2.5
    w=np.array([0.15,0.10,0.05])
    IB,tot,mean=info_B(gam,bet,nu,w,2)
    print('total weight',tot,'max|mean score|',np.abs(mean).max())
    IA=info_A(gam,bet,nu,w,2)
    names=['g0','g1','g2','b0','b1','b2','nu','w0','w1','w2']
    for m in (200,500,1000):
        print(m,'A',np.round(cr(IA,m),3)); print(m,'B',np.round(cr(IB,m),3))
    print(np.linalg.eigvalsh(IB))
