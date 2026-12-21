import numpy as np, pickle, warnings, itertools
warnings.filterwarnings('ignore')
from lib import *; from hyb import *
R=pickle.load(open('step2.pkl','rb')); d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values; te=R['te']
F=feats(d); F['exposure']=e; h=pickle.load(open('hyb1.pkl','rb')); b=R['beta']; muhat=np.exp(X@b)
xcols=lambda pref:[i for i,nm in enumerate(names) if nm.startswith(pref)]
G=[('veh_value',[1],['veh_value']),('veh_body',xcols('body='),[c for c in F.columns if c.startswith('b_')]),('veh_age',xcols('veh_age='),['veh_age']),
   ('gender',xcols('gender='),['gender']),('area',xcols('area='),['area']),('agecat',xcols('agecat='),['agecat'])]
P=6
def parts(Xg,Fd,ee):
    W,lam=h.predict_parts(Xg,Fd,ee); mu=np.exp(Xg@b)
    return mu*W[:,2]*lam, mu*W[:,1]       # g_P, g_1
rng=np.random.default_rng(11)
ne,nb=400,50
ex=rng.choice(te,ne,replace=False); bg=rng.choice(te,nb,replace=False)
subsets=[s for r in range(P+1) for s in itertools.combinations(range(P),r)]
sidx={s:i for i,s in enumerate(subsets)}
from math import factorial
phi_P=np.zeros((ne,P)); phi_1=np.zeros((ne,P)); gfull=np.zeros(ne); gbar=np.zeros(ne)
Fc=F.columns.tolist()
for a,i in enumerate(ex):
    # build data for all subsets x background
    Xr=np.repeat(X[bg][None],len(subsets),0).copy(); Fr=np.repeat(F.iloc[bg].values[None],len(subsets),0).copy()
    for si,s in enumerate(subsets):
        for j in s:
            _,xc,fc=G[j]
            Xr[si][:,xc]=X[i][xc]; 
            for c in fc: Fr[si][:,Fc.index(c)]=F.iloc[i][c]
    Fr[:,:,Fc.index('exposure')]=e[i]
    Xf=Xr.reshape(-1,X.shape[1]); Ff=pd.DataFrame(Fr.reshape(-1,len(Fc)),columns=Fc); ee=np.full(len(Xf),e[i])
    gp,g1=parts(Xf,Ff,ee); gp=gp.reshape(len(subsets),nb).mean(1); g1=g1.reshape(len(subsets),nb).mean(1)
    for j in range(P):
        for s in subsets:
            if j in s: continue
            wgt=factorial(len(s))*factorial(P-len(s)-1)/factorial(P)
            s2=tuple(sorted(s+(j,)))
            phi_P[a,j]+=wgt*(gp[sidx[s2]]-gp[sidx[s]]); phi_1[a,j]+=wgt*(g1[sidx[s2]]-g1[sidx[s]])
    gfull[a]=gp[sidx[tuple(range(P))]]+g1[sidx[tuple(range(P))]]; gbar[a]=gp[0]+g1[0]
eff=np.abs(phi_P.sum(1)+phi_1.sum(1)-(gfull-gbar)).max(); print('efficiency err',eff)
phi=phi_P+phi_1
# groups
vv=d.veh_value.values[ex]; top=vv>=np.quantile(d.veh_value.values[te],0.9); a1=d.agecat.values[ex]==1
def ci(x):
    rr=np.random.default_rng(5); bs=[x[rr.integers(0,len(x),len(x))].mean() for _ in range(2000)]; return x.mean(),np.quantile(bs,.025),np.quantile(bs,.975)
res=dict(n_top=int(top.sum()),n_a1=int(a1.sum()),mean_abs=np.abs(phi).mean(0),names=[g[0] for g in G],gbar=gbar.mean(),gmean_test=float(np.mean(PRED:=0)) if False else None)
res['top_vv_total']=ci(phi[top,0]); res['top_vv_g1']=ci(phi_1[top,0]); res['a1_total']=ci(phi[a1,5]); res['a1_g1']=ci(phi_1[a1,5])
res['share_g1_vv']=res['top_vv_g1'][0]/res['top_vv_total'][0]
res['mean_g_expl']=gfull.mean(); res['maxrel']=eff
print(res)
pickle.dump(dict(phi_P=phi_P,phi_1=phi_1,res=res,ex=ex),open('shap.pkl','wb'))
