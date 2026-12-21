"""Example 1 (Scheme A): XGBoost with the Z_kIPG negative log-likelihood as loss (custom objective)
vs XGBoost with the Tweedie loss.  k=-1 is the uninflated compound Poisson-gamma (Tweedie family, Scheme A)."""
import numpy as np, pickle, xgboost as xgb, itertools, warnings, time, sys
warnings.filterwarnings('ignore')
from lib import *; from hyb import feats
R=pickle.load(open('step2.pkl','rb')); d=load(); X,names=design(d)
N=d.numclaims.values; Nf=N.astype(float); S=d.claimcst0.values; e=d.exposure.values
F=feats(d); Fc=F.copy(); Fc['exposure']=e
tr,te=R['tr'],R['te']; rng=np.random.default_rng(3); p=rng.permutation(len(tr)); a,v=tr[p[:int(.8*len(tr))]],tr[p[int(.8*len(tr)):]]
GRID=list(itertools.product((2,3,4),(0.05,0.1)))

def parts(Nn,lam,w):
    q=1-w.sum(); pn=np.exp(pois_logpmf(Nn,lam)); pi=q*pn
    for j in range(len(w)): pi=pi+w[j]*(Nn==j)
    rho=q*pn/pi; tau=np.column_stack([w[j]*(Nn==j)/pi for j in range(len(w))]) if len(w) else np.zeros((len(Nn),0))
    return pi,rho,tau

INIT='glm'
def fit_count(k,dep,lr,itr,iva=None,max_rounds=1500,B=5,rounds=None):
    Xg,ee,NN=X[itr],e[itr],N[itr]
    if INIT=='const': Xg=Xg[:,:1]
    g=poisson_irls(Xg,NN.astype(float),np.log(ee)); w=np.zeros(0)
    if k>=0:
        th,_=Freq('z',Xg,NN,ee,k).fit(np.r_[g,np.full(k+1,0.02)]); g=th[:Xg.shape[1]]; w=th[Xg.shape[1]:]
    if INIT=='const': g=np.r_[g,np.zeros(X.shape[1]-1)]
    st=dict(w=w.copy()); NNf=NN.astype(float)
    dtr=xgb.DMatrix(Fc.iloc[itr],base_margin=np.log(ee)+X[itr]@g)
    if iva is not None: dva=xgb.DMatrix(Fc.iloc[iva],base_margin=np.log(e[iva])+X[iva]@g)
    def obj(pr,dm):
        lam=np.exp(pr); _,rho,_=parts(NN,lam,st['w']); return rho*(lam-NNf),np.maximum(rho*lam,1e-8)
    prm=dict(max_depth=dep,eta=lr,reg_lambda=1.0,min_child_weight=1.0,tree_method='hist',verbosity=0,nthread=1,seed=1)
    bst=None; tot=0; curve=[]; target=rounds if rounds else max_rounds
    while tot<target:
        bst=xgb.train(prm,dtr,B,obj=obj,xgb_model=bst); tot+=B
        lam=np.exp(bst.predict(dtr,output_margin=True)); _,_,tau=parts(NN,lam,st['w'])
        if k>=0: st['w']=tau.mean(0)
        if iva is not None:
            lv=np.exp(bst.predict(dva,output_margin=True)); pi,_,_=parts(N[iva],lv,st['w']); curve.append((tot,np.log(pi).sum()))
            if len(curve)>20 and max(c[1] for c in curve[-20:])<max(c[1] for c in curve)-1e-9: break   # 70 rounds patience
    return dict(bst=bst,g=g,w=st['w'],k=k,rounds=tot,curve=curve)
def pred_count(m,idx):
    d_=xgb.DMatrix(Fc.iloc[idx],base_margin=np.log(e[idx])+X[idx]@m['g']); lam=np.exp(m['bst'].predict(d_,output_margin=True))
    w=m['w']; q=1-w.sum(); EN=q*lam+sum(j*w[j] for j in range(1,len(w)))
    pi,_,_=parts(N[idx],lam,w); return EN,lam,np.log(pi).sum()

def tune_fit_count(k):
    best=None; t0=time.time()
    for dep,lr in GRID:
        m=fit_count(k,dep,lr,a,v); c=np.array([x[1] for x in m['curve']]); i=int(c.argmax())
        print('count k',k,dep,lr,'val ll',round(c[i],2),'at',m['curve'][i][0],round(time.time()-t0),flush=True)
        if best is None or c[i]>best[0]: best=(c[i],dep,lr,m['curve'][i][0])
    sc,dep,lr,nr=best; nr=max(5,int(round(nr*1.25/5)*5)); m=fit_count(k,dep,lr,tr,rounds=nr)
    m.update(depth=dep,lr=lr,val=sc); return m

def tune_fit_sev():
    pos=lambda ix: ix[N[ix]>0]
    def dm(ix): ix=pos(ix); return xgb.DMatrix(F.iloc[ix],label=S[ix]/N[ix],weight=Nf[ix])
    best=None
    for dep,lr in GRID:
        pr=dict(objective='reg:gamma',eval_metric='gamma-nloglik',max_depth=dep,eta=lr,tree_method='hist',verbosity=0,nthread=1,seed=1)
        b=xgb.train(pr,dm(a),3000,evals=[(dm(v),'v')],early_stopping_rounds=60,verbose_eval=False)
        print('sev',dep,lr,round(b.best_score,5),b.best_iteration+1,flush=True)
        if best is None or b.best_score<best[0]: best=(b.best_score,dep,lr,b.best_iteration+1)
    sc,dep,lr,nr=best; nr=int(round(nr*1.25)); pr=dict(objective='reg:gamma',max_depth=dep,eta=lr,tree_method='hist',verbosity=0,nthread=1,seed=1)
    b=xgb.train(pr,dm(tr),nr); return dict(bst=b,depth=dep,lr=lr,rounds=nr)

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=='const': INIT='const'
    TAG='' if INIT=='glm' else 'c'
    sev=tune_fit_sev(); mu_te=sev['bst'].predict(xgb.DMatrix(F.iloc[te]))
    OUT={'sev':{k:v for k,v in sev.items() if k!='bst'}}; PRED={}
    for k in (-1,0,1,2):
        m=tune_fit_count(k); EN,lam,llte=pred_count(m,te); _,lamtr,lltr=pred_count(m,tr)
        key=f'A{k}'; PRED[key]=EN*mu_te
        OUT[key]=dict(depth=m['depth'],lr=m['lr'],rounds=m['rounds'],val=m['val'],ll_te=llte,ll_tr=lltr,w=m['w'],EN_mean=EN.mean(),
                      lam_sd=float(np.std(np.log(lam))))
        print(key,{a_:(round(b,4) if np.isscalar(b) else np.round(b,4)) for a_,b in OUT[key].items()},flush=True)
        pickle.dump((OUT,PRED),open(f'ex1{TAG}.pkl','wb'))
