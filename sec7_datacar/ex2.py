"""Example 2 (Scheme B, claim counts latent): EM-XGBoost for Z_kIPG (k>=1) versus EM-Tweedie (k=-1: uninflated
compound Poisson-gamma, the Tweedie family).  Boosted lambda(x), mu(x); softmax-boosted inflation weights for k>=0."""
import numpy as np, pickle, xgboost as xgb, warnings, time, sys
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize_scalar
warnings.filterwarnings('ignore')
from lib import *; from hyb import feats, softmax
R=pickle.load(open('step2.pkl','rb')); d=load(); X,names=design(d)
S=d.claimcst0.values; e=d.exposure.values
F=feats(d); Fc=F.copy(); Fc['exposure']=e
tr,te=R['tr'],R['te']; rng=np.random.default_rng(3); p=rng.permutation(len(tr)); a,v=tr[p[:int(.8*len(tr))]],tr[p[int(.8*len(tr)):]]
MN=12

def estep(S_,lam,mu,nu,W,k):
    """posterior quantities; W is (n,K) regime probabilities (K=k+2, last = Poisson regime; K=1 if k=-1)."""
    n=len(S_); pos=S_>0; K=W.shape[1]; q=W[:,-1]
    rho=np.ones(n); Nt=np.zeros(n); Nb=np.zeros(n); T=np.zeros((n,K)); T[:,-1]=1; ll=np.zeros(n); Rn=np.zeros((pos.sum(),MN))
    # zero cost: N=0
    z=~pos
    if k>=0:
        inf0=W[z,0]; poi0=q[z]*np.exp(-lam[z]); den=inf0+poi0
        rho[z]=poi0/den; T[z,0]=inf0/den; T[z,-1]=poi0/den; ll[z]=np.log(den)
    else:
        ll[z]=-lam[z]
    nn=np.arange(1,MN+1)[None,:]; a_=nn*nu; Sp=S_[pos]; mp=mu[pos]; lp=lam[pos]
    lg=a_*np.log(nu/mp)[:,None]-gammaln(a_)+(a_-1)*np.log(Sp)[:,None]-(nu*Sp/mp)[:,None]
    LP=np.log(q[pos])[:,None]+nn*np.log(lp)[:,None]-lp[:,None]-gammaln(nn+1)+lg
    parts=[LP]
    if k>=1: parts.append(np.log(W[pos][:,1:k+1])+lg[:,:k])
    L=np.concatenate(parts,1); den=logsumexp(L,1); P=np.exp(L-den[:,None])
    RP=P[:,:MN]; rho[pos]=RP.sum(1); Nt[pos]=(RP*nn).sum(1); ll[pos]=den
    Rn[:]=RP
    if k>=1:
        RI=P[:,MN:]; T[np.ix_(pos,range(1,k+1))]=RI; T[pos,-1]=rho[pos]; T[pos,0]=0; Rn[:,:k]+=RI
    else:
        T[pos,-1]=rho[pos]
    Nb[pos]=(Rn*nn).sum(1)
    return dict(rho=rho,Nt=Nt,Nb=Nb,T=T,ll=ll.sum(),llv=ll,Rn=Rn,pos=pos)

class EMB:
    def __init__(self,k,depth=3,lr=0.1,B=5,T0=0,sev_iters=2): self.k,self.depth,self.lr,self.B,self.T0,self.sev_iters=k,depth,lr,B,T0,sev_iters
    def _margins(self,idx,ref=None):
        pass
    def fit(self,itr,iva=None,iters=100,patience=25):
        k=self.k; K=k+2 if k>=0 else 1; e_=e[itr]; S_=S[itr]; pos=S_>0; ntr=len(itr)
        p1=pos.mean(); lam0=-np.log(1-p1)/e_.mean(); mu0=S_[pos].mean()/1.08; self.nu=0.75
        self.lam0,self.mu0=lam0,mu0
        base_w=np.log(np.r_[[0.2]+[0.02]*k,1-0.2-0.02*k]) if k>=0 else np.zeros(1)
        # homogeneous Scheme-B maximum likelihood as the starting point of the boosting (same for every k)
        from scipy.optimize import minimize
        def nll(th):
            z=np.r_[th[3:],0.0] if k>=0 else np.zeros(1); Wc=np.exp(z-z.max()); Wc/=Wc.sum()
            return -estep(S_,e_*np.exp(th[0]),np.full(ntr,np.exp(th[1])),np.exp(th[2]),np.tile(Wc,(ntr,1)),k)['ll']/ntr
        th0=np.r_[np.log(lam0),np.log(mu0),np.log(0.75),(np.log([0.2]+[0.02]*k)-np.log(1-0.2-0.02*k)) if k>=0 else []]
        rr=minimize(nll,th0,method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-14,gtol=1e-8)); th=rr.x
        lam0,mu0,self.nu=float(np.exp(th[0])),float(np.exp(th[1])),float(np.exp(th[2])); self.lam0,self.mu0=lam0,mu0
        if k>=0:
            z=np.r_[th[3:],0.0]; base_w=z-np.log(np.exp(z).sum())
            wf=np.maximum(np.exp(base_w[:-1]),0.01); base_w=np.log(np.r_[wf,1-wf.sum()])   # floor 0.01: EM cannot leave the boundary
        self.hom=dict(ll=-rr.fun*ntr,lam0=lam0,mu0=mu0,nu=self.nu,w=np.exp(base_w))
        self.base_w=base_w.copy()
        prm=dict(max_depth=self.depth,eta=self.lr,reg_lambda=1.0,min_child_weight=1.0,tree_method='hist',verbosity=0,nthread=1,seed=1)
        dL=xgb.DMatrix(Fc.iloc[itr],base_margin=np.log(e_)+np.log(lam0))
        ipos=itr[pos]; dM=xgb.DMatrix(F.iloc[ipos],base_margin=np.full(len(ipos),np.log(mu0)))
        dW=xgb.DMatrix(Fc.iloc[itr],base_margin=np.tile(base_w,(ntr,1)).ravel()) if k>=0 else None
        if iva is not None:
            dLv=xgb.DMatrix(Fc.iloc[iva],base_margin=np.log(e[iva])+np.log(lam0)); dMv=xgb.DMatrix(F.iloc[iva],base_margin=np.full(len(iva),np.log(mu0)))
            dWv=xgb.DMatrix(Fc.iloc[iva],base_margin=np.tile(base_w,(len(iva),1)).ravel()) if k>=0 else None
        self.bl=self.bm=self.bw=None; self.curve=[]; best=-np.inf;
        wc=np.exp(base_w)
        for it in range(iters):
            lam=np.exp(self.bl.predict(dL,output_margin=True)) if self.bl else e_*lam0
            mup=np.exp(self.bm.predict(dM,output_margin=True)) if self.bm else np.full(len(ipos),mu0)
            mu=np.full(ntr,mu0); mu[pos]=mup
            if k>=0:
                Wm=softmax((self.bw.predict(dW,output_margin=True).reshape(-1,K)) if self.bw else np.tile(base_w,(ntr,1)))
            else: Wm=np.ones((ntr,1))
            E=estep(S_,lam,mu,self.nu,Wm,k)
            # nu update
            nn=np.arange(1,MN+1)[None,:]; Sp=S_[pos]; Rn=E['Rn']; mp=mu[pos]
            def negQ(nu):
                a_=nn*nu
                return -(Rn*(a_*np.log(nu/mp)[:,None]-gammaln(a_)+(a_-1)*np.log(Sp)[:,None]-(nu*Sp/mp)[:,None])).sum()
            self.nu=float(minimize_scalar(negQ,bounds=(0.2,5),method='bounded').x); nu=self.nu
            rho,Nt,Nb,T=E['rho'],E['Nt'],E['Nb'],E['T']; Spos=S_[pos]; Nbp=Nb[pos]
            def objL(pr,dm): l=np.exp(pr); return rho*l-Nt,np.maximum(rho*l,1e-8)
            def objM(pr,dm): m=np.exp(pr); r=Spos/m; return nu*(Nbp-r),np.maximum(nu*r,1e-8)
            self.bl=xgb.train(prm,dL,self.B,obj=objL,xgb_model=self.bl)
            if it<self.sev_iters: self.bm=xgb.train(prm,dM,self.B,obj=objM,xgb_model=self.bm)
            if k>=0:
                if it<self.T0:
                    wc=T.mean(0); base_w=np.log(wc); self.base_w=base_w.copy()
                    dW.set_base_margin(np.tile(base_w,(ntr,1)).ravel())
                    if iva is not None: dWv.set_base_margin(np.tile(base_w,(len(iva),1)).ravel())
                else:
                    def objW(pr,dm): P=softmax(pr.reshape(-1,K)); return (P-T).ravel(),np.full(P.size,0.5)
                    prw=dict(prm,num_class=K,objective='multi:softprob')
                    self.bw=xgb.train(prw,dW,self.B,obj=objW,xgb_model=self.bw)
            if iva is not None:
                self.nu_=nu
                llv=self._ll(iva,dLv,dMv,dWv); self.curve.append((it+1,llv,E['ll'],nu))
                if llv>best+1e-9: best=llv; bi=it
                if it-bi>=patience: break
        self.iters=it+1; return self
    def _ll(self,idx,dL_,dM_,dW_):
        k=self.k; lam=np.exp(self.bl.predict(dL_,output_margin=True)); mu=np.exp(self.bm.predict(dM_,output_margin=True))
        K=k+2 if k>=0 else 1
        if k>=0:
            Wm=softmax(self.bw.predict(dW_,output_margin=True).reshape(-1,K)) if self.bw else softmax(np.tile(self.base_w,(len(idx),1)))
        else: Wm=np.ones((len(idx),1))
        return estep(S[idx],lam,mu,self.nu,Wm,k)['ll']
    def predict(self,idx):
        k=self.k; K=k+2 if k>=0 else 1; n=len(idx)
        lam=np.exp(self.bl.predict(xgb.DMatrix(Fc.iloc[idx],base_margin=np.log(e[idx])+np.log(self.lam0)),output_margin=True))
        mu=np.exp(self.bm.predict(xgb.DMatrix(F.iloc[idx],base_margin=np.full(n,np.log(self.mu0))),output_margin=True))
        if k>=0:
            dW=xgb.DMatrix(Fc.iloc[idx],base_margin=np.tile(self.base_w,(n,1)).ravel())
            Wm=softmax(self.bw.predict(dW,output_margin=True).reshape(-1,K)) if self.bw else softmax(np.tile(self.base_w,(n,1)))
        else: Wm=np.ones((n,1))
        q=Wm[:,-1]; EN=q*lam+sum(j*Wm[:,j] for j in range(1,k+1)) if k>=1 else q*lam
        ll=estep(S[idx],lam,mu,self.nu,Wm,k)['ll']
        return EN*mu,dict(lam=lam,mu=mu,W=Wm,ll=ll,llv=estep(S[idx],lam,mu,self.nu,Wm,k)['llv'])

GRID=[(2,0.1),(3,0.1),(4,0.1)]
if __name__=="__main__":
    ks=[int(x) for x in sys.argv[1].split(',')]
    OUT={}; PRED={}
    for k in ks:
        best=None; t0=time.time()
        for dep,lr in GRID:
            m=EMB(k,dep,lr).fit(a,v,iters=150); c=np.array([x[1] for x in m.curve]); i=int(c.argmax())
            print('EM k',k,dep,lr,'val ll',round(c[i],2),'at it',m.curve[i][0],'of',m.iters,'nu',round(m.curve[i][3],3),round(time.time()-t0),flush=True)
            if best is None or c[i]>best[0]: best=(c[i],dep,lr,m.curve[i][0],m.curve)
        sc,dep,lr,nit,curve=best; nit=max(10,int(round(nit*1.25)))
        m=EMB(k,dep,lr).fit(tr,None,iters=nit)
        pr,info=m.predict(te); _,itr_=m.predict(tr)
        key=f'EM{k}'; PRED[key]=pr
        W=info['W']
        OUT[key]=dict(depth=dep,lr=lr,iters=nit,val=sc,ll_te=info['ll'],ll_tr=itr_['ll'],nu=m.nu,Wmean=W.mean(0),Wsd=W.std(0),lam_sd=float(np.log(info['lam']/e[te]).std()),
                      curve=curve,EN=float(pr.mean()))
        print(key,{a_:(round(b,4) if np.isscalar(b) else np.round(b,4)) for a_,b in OUT[key].items() if a_!='curve'},flush=True)
        pickle.dump((OUT,PRED),open(f'ex2_{sys.argv[1].replace(",","_")}.pkl','wb'))
