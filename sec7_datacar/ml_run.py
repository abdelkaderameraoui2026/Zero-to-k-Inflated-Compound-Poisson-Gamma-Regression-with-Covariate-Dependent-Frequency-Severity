import numpy as np, pickle, time, xgboost as xgb, itertools, warnings
warnings.filterwarnings('ignore')
from lib import *; from hyb import *
R=pickle.load(open('step2.pkl','rb')); d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values
F=feats(d); F['exposure']=e
tr,te=R['tr'],R['te']; b=R['beta']; muhat=np.exp(X@b)
rng=np.random.default_rng(3); p=rng.permutation(len(tr)); a,v=tr[p[:int(.8*len(tr))]],tr[p[int(.8*len(tr)):]]
GRID=list(itertools.product((2,3,4),(0.05,0.1)))
OUT={'grid':GRID}; PRED={}
def dm(idx,label=None,margin=None):
    return xgb.DMatrix(F.iloc[idx],label=label,base_margin=margin)
# ---------- Tweedie XGB, Poisson XGB
PW=R['tweedie']['p']
for nm,obj,met,extra in (('TweedieXGB','reg:tweedie',f'tweedie-nloglik@{PW:.3f}',dict(tweedie_variance_power=PW)),('PoissonXGB','count:poisson','poisson-nloglik',{})):
    y=S if nm=='TweedieXGB' else N.astype(float)
    best=None; t0=time.time()
    for dep,lr in GRID:
        pr=dict(objective=obj,eval_metric=met,max_depth=dep,eta=lr,tree_method='hist',verbosity=0,nthread=2,seed=1,**extra)
        da=dm(a,y[a],np.log(e[a])); dv=dm(v,y[v],np.log(e[v]))
        bst=xgb.train(pr,da,3000,evals=[(dv,'v')],early_stopping_rounds=60,verbose_eval=False)
        sc=bst.best_score
        if best is None or sc<best[0]: best=(sc,dep,lr,bst.best_iteration+1)
        print(nm,dep,lr,round(sc,5),bst.best_iteration+1,round(time.time()-t0),flush=True)
    sc,dep,lr,nr=best; nr=int(round(nr*1.25))
    pr=dict(objective=obj,eval_metric=met,max_depth=dep,eta=lr,tree_method='hist',verbosity=0,nthread=2,seed=1,**extra)
    bst=xgb.train(pr,dm(tr,y[tr],np.log(e[tr])),nr)
    pred=bst.predict(dm(te,None,np.log(e[te])))
    OUT[nm]=dict(depth=dep,lr=lr,rounds=nr,val=sc)
    if nm=='TweedieXGB': PRED[nm]=pred
    else:
        lam_tr=bst.predict(dm(tr,None,np.log(e[tr]))); lam_te=pred
        PRED[nm]=lam_te*muhat[te]
        OUT[nm]['ll_tr']=pois_logpmf(N[tr].astype(float),lam_tr).sum(); OUT[nm]['ll_te']=pois_logpmf(N[te].astype(float),lam_te).sum()
# ---------- Multinomial {0,1,2+}
cls=np.minimum(N,2); best=None
for dep,lr in GRID:
    pr=dict(objective='multi:softprob',num_class=3,eval_metric='mlogloss',max_depth=dep,eta=lr,tree_method='hist',verbosity=0,nthread=2,seed=1)
    bst=xgb.train(pr,dm(a,cls[a]),3000,evals=[(dm(v,cls[v]),'v')],early_stopping_rounds=60,verbose_eval=False)
    print('Multi',dep,lr,round(bst.best_score,5),bst.best_iteration+1,flush=True)
    if best is None or bst.best_score<best[0]: best=(bst.best_score,dep,lr,bst.best_iteration+1)
sc,dep,lr,nr=best; nr=int(round(nr*1.25))
pr=dict(objective='multi:softprob',num_class=3,max_depth=dep,eta=lr,tree_method='hist',verbosity=0,nthread=2,seed=1)
bst=xgb.train(pr,dm(tr,cls[tr]),nr); P=bst.predict(dm(te)); n2=N[tr][N[tr]>=2].mean()
PRED['MultiXGB']=(P[:,1]+n2*P[:,2])*muhat[te]; OUT['MultiXGB']=dict(depth=dep,lr=lr,rounds=nr,val=sc,n2=n2)
pickle.dump((OUT,PRED),open('ml_partial.pkl','wb'))
# ---------- Hybrids
for k in (0,1,2):
    best=None; t0=time.time()
    for dep,lr in GRID:
        h=Hybrid(k,depth=dep,lr=lr).fit(X[a],F.iloc[a],N[a],e[a],max_rounds=800,val=(X[v],F.iloc[v],N[v],e[v]))
        cv=np.array([c[1] for c in h.curve]); i=int(cv.argmax())
        print('Hyb k',k,dep,lr,'best val ll',round(cv[i],2),'at',h.curve[i][0],'final',round(cv[-1],2),round(time.time()-t0),flush=True)
        if best is None or cv[i]>best[0]: best=(cv[i],dep,lr,h.curve[i][0])
    sc,dep,lr,nr=best; nr=int(round(nr*1.25/5)*5); nr=max(nr,5)
    h=Hybrid(k,depth=dep,lr=lr).fit(X[tr],F.iloc[tr],N[tr],e[tr],max_rounds=nr)
    Wte,lam_te=h.predict_parts(X[te],F.iloc[te],e[te]); Wtr,lam_tr=h.predict_parts(X[tr],F.iloc[tr],e[tr])
    key=f'Hyb{k}'; ET=h.mean_count(X[te],F.iloc[te],e[te])
    PRED[key]=ET*muhat[te]
    OUT[key]=dict(depth=dep,lr=lr,rounds=h.rounds,val=sc,ll_tr=h.ll(N[tr],lam_tr,Wtr),ll_te=h.ll(N[te],lam_te,Wte),gam=h.g,
                  wmean=Wte.mean(0),wsd=Wte.std(0))
    pickle.dump(h,open(f'hyb{k}.pkl','wb'))
    print(key,OUT[key]['ll_tr'],OUT[key]['ll_te'],OUT[key]['wmean'],OUT[key]['wsd'],flush=True)
pickle.dump((OUT,PRED),open('ml.pkl','wb'))
