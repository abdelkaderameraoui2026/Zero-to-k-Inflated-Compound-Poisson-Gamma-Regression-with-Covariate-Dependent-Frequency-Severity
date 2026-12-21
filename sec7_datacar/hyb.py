import numpy as np, xgboost as xgb
from lib import *

def feats(d):
    F=pd.DataFrame({'veh_value':d.veh_value.values,'veh_age':d.veh_age.values,'gender':(d.gender=='M').astype(int).values,
                    'area':d.area.map({c:i for i,c in enumerate('ABCDEF')}).values,'agecat':d.agecat.values})
    for b in ['Sedan','Hatchback','StationWagon','UteTruck','Other']: F['b_'+b]=(d.body==b).astype(int).values
    return F

def softmax(m):
    m=m-m.max(1,keepdims=True); ex=np.exp(m); return ex/ex.sum(1,keepdims=True)

class Hybrid:
    """EM-XGBoost for Z_kIPG (Scheme A). K=k+2 classes; last class = Poisson regime."""
    def __init__(self,k,depth=4,lr=0.1,B_step=5,reg_lambda=1.0,mcw=1.0):
        self.k,self.depth,self.lr,self.B_step,self.lam_reg,self.mcw=k,depth,lr,B_step,reg_lambda,mcw
        self.K=k+2

    def _estep(self,N,lam,W):
        k=self.k; n=len(N); K=self.K
        q=W[:,k+1]; pn=np.exp(pois_logpmf(N,lam))
        pi=q*pn
        for j in range(k+1): pi=pi+W[:,j]*(N==j)
        T=np.zeros((n,K))
        for j in range(k+1): T[:,j]=W[:,j]*(N==j)/pi
        T[:,k+1]=q*pn/pi
        return T,np.log(pi).sum()

    def ll(self,N,lam,W):
        return self._estep(N,lam,W)[1]

    def fit(self,Xg,F,N,e,max_rounds=600,val=None,init=None,verbose=False):
        """Xg: GLM design (n,p), F: tree features DataFrame (with exposure col), val=(Xg,F,N,e) -> returns curve"""
        k,K=self.k,self.K; n=len(N)
        g=poisson_irls(Xg,N.astype(float),np.log(e))
        # initial logits from homogeneous Z_kIPG weights
        fz=Freq('z',Xg,N,e,k); thz,_=fz.fit(np.r_[g,np.full(k+1,0.02)])
        g=thz[:Xg.shape[1]]; w0=thz[Xg.shape[1]:]; base=np.log(np.r_[w0,1-w0.sum()])
        self.base=base
        dtr=xgb.DMatrix(F,base_margin=np.tile(base,(n,1)).ravel())
        params=dict(max_depth=self.depth,eta=self.lr,reg_lambda=self.lam_reg,min_child_weight=self.mcw,tree_method='hist',
                    num_class=K,objective='multi:softprob',verbosity=0,nthread=2,seed=1)
        booster=None; curve=[]; tot=0; self.curve=[]
        margin=np.tile(base,(n,1))
        if val is not None:
            Xv,Fv,Nv,ev=val; dv=xgb.DMatrix(Fv,base_margin=np.tile(base,(len(Nv),1)).ravel())
        while tot<max_rounds:
            lam=e*np.exp(Xg@g); W=softmax(margin)
            T,ll=self._estep(N,lam,W)
            # M-step Poisson block (weights rho)
            g=poisson_irls(Xg,N.astype(float),np.log(e),w=T[:,k+1],beta=g,it=8)
            Tc=T
            def obj(preds,dm):
                P=softmax(preds.reshape(-1,K)); gr=P-Tc; he=np.full_like(gr,0.5)
                return gr.ravel(),he.ravel()
            booster=xgb.train(params,dtr,num_boost_round=self.B_step,obj=obj,xgb_model=booster)
            tot+=self.B_step
            margin=booster.predict(dtr,output_margin=True).reshape(-1,K)
            if val is not None:
                mv=booster.predict(dv,output_margin=True).reshape(-1,K)
                lv=self.ll(Nv,ev*np.exp(Xv@g),softmax(mv)); self.curve.append((tot,lv,ll))
        self.g=g; self.booster=booster; self.rounds=tot
        return self

    def predict_parts(self,Xg,F,e):
        K=self.K; k=self.k
        dm=xgb.DMatrix(F,base_margin=np.tile(self.base,(len(F),1)).ravel())
        W=softmax(self.booster.predict(dm,output_margin=True).reshape(-1,K))
        lam=e*np.exp(Xg@self.g)
        return W,lam

    def mean_count(self,Xg,F,e):
        W,lam=self.predict_parts(Xg,F,e); k=self.k
        return W[:,k+1]*lam+sum(j*W[:,j] for j in range(1,k+1))
