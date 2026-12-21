import numpy as np, pickle, time, json
from lib import *
R=pickle.load(open('step1.pkl','rb'))
d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values
tr,te=R['tr'],R['te']; Xtr,Xte=X[tr],X[te]; ntr=len(tr)
b,nu=R['beta'],R['nu']; p=20
# ---- hurdle (separable)
def logit_fit(Xa,y):
    t=np.zeros(Xa.shape[1]); t[0]=np.log(y.mean()/(1-y.mean()))
    for _ in range(100):
        pr=expit(Xa@t); W=pr*(1-pr); tn=t+np.linalg.solve(Xa.T@(Xa*W[:,None]),Xa.T@(y-pr))
        if np.max(abs(tn-t))<1e-10: t=tn;break
        t=tn
    return t
from scipy.optimize import minimize
def trunc_pois_fit(Xa,y,ea):
    def f(g):
        lam=ea*np.exp(Xa@g); return -(pois_logpmf(y,lam)-np.log1p(-np.exp(-lam))).sum()
    def gr(g):
        lam=ea*np.exp(Xa@g); r=y-lam*(1+np.exp(-lam)/(1-np.exp(-lam)))  # d/dlogl
        return -(r[:,None]*Xa).sum(0)
    g0=np.zeros(Xa.shape[1]); g0[0]=np.log(0.1)
    r=minimize(f,g0,jac=gr,method='L-BFGS-B',options=dict(maxiter=3000,ftol=1e-15,gtol=1e-8)); return r.x,-r.fun
pos=N[tr]>0
tg=logit_fit(Xtr,pos.astype(float)); th2,llt=trunc_pois_fit(Xtr[pos],N[tr][pos].astype(float),e[tr][pos])
hf=Freq('hurdle',Xtr,N[tr],e[tr]); th_h=np.r_[tg,th2]; ll_h=hf.loglik(th_h); print('hurdle ll',ll_h,'check',llt)
ht=Freq('hurdle',Xte,N[te],e[te]); llte_h=ht.loglik(th_h)
gte=hf.mean(th_h,Xte,e[te])*np.exp(Xte@b)
R['fits']['Hurdle'].update(th=th_h,ll=ll_h,llte=llte_h,aic=-2*ll_h+80,bic=-2*ll_h+40*np.log(ntr),gte=gte)
print('Hurdle',ll_h,llte_h)
# ---- sequential LR
ll={k:R['fits'][k]['ll'] for k in ('CPG','ZIPG0','Z1IPG','Z2IPG')}
seq=[]
for a,bb in (('CPG','ZIPG0'),('ZIPG0','Z1IPG'),('Z1IPG','Z2IPG')):
    LR=2*(ll[bb]-ll[a]); seq.append((a,bb,LR,0.5*chi2.sf(LR,1)))
print('seq',seq); R['seq']=seq
LRc=2*(ll['Z1IPG']-ll['CPG']); print('CPG->Z1 joint',LRc)
# ---- profile intervals Z1IPG for w0,w1
f1=Freq('z',Xtr,N[tr],e[tr],1); th1=R['fits']['Z1IPG']['th']; llmax=R['fits']['Z1IPG']['ll']
prof={}
for j,nm in ((20,'w0'),(21,'w1')):
    grid=np.linspace(max(th1[j]*0.2,1e-4),th1[j]*2.5 if j==20 else th1[j]*4,41)
    if j==20: grid=np.linspace(0.02,0.8,60)
    else: grid=np.linspace(0.0,0.06,41)
    vals=[]
    start=th1.copy()
    for v in grid:
        t,l=f1.fit(start,free={j:v}); vals.append(l); 
    vals=np.array(vals); prof[nm]=(grid,vals)
    ok=grid[2*(llmax-vals)<=3.841]; print(nm,th1[j],'CI',ok.min(),ok.max())
R['prof']={k:(v[0],v[1]) for k,v in prof.items()}
# ---- Wald proportionality (Scheme A, uninflated)
thc=R['fits']['CPG']['th']; lam=e[tr]*np.exp(Xtr@thc)
Vg=np.linalg.inv(Xtr.T@(Xtr*lam[:,None])); Vb=np.linalg.inv(nu*Xtr.T@(Xtr*lam[:,None]))
# I_nu: sum_i E[(N^2 psi'(N nu) - N/nu) 1{N>=1}]
nn=np.arange(1,15)[None,:]
inu=(np.exp(pois_logpmf(nn,lam[:,None]))*(nn**2*polygamma(1,nn*nu)-nn/nu)).sum()
Vnu=1/inu
g_=thc[1:]; b_=b[1:]; delta=g_-nu*b_
Vd=Vg[1:,1:]+nu**2*Vb[1:,1:]+np.outer(b_,b_)*Vnu
W=delta@np.linalg.solve(Vd,delta); z=delta/np.sqrt(np.diag(Vd))
print('nu',nu,'Vnu',Vnu,'W',W,'p',chi2.sf(W,19))
R['wald']=dict(delta=delta,z=z,W=W,pval=chi2.sf(W,19),gamma=g_,beta=b_,sd=np.sqrt(np.diag(Vd)),se_g=np.sqrt(np.diag(Vg))[1:],se_b=np.sqrt(np.diag(Vb))[1:],nu_se=np.sqrt(Vnu))
for nm,gg,bb,zz in zip(names[1:],g_,b_,z): print(f'{nm:20s} {gg:7.3f} {bb:7.3f} {zz:6.2f}')
# ---- Scheme B: CPG unconstrained vs Tweedie
sb=SB(None,S[tr],e[tr],Xtr)
t0=time.time()
th0=np.r_[thc,b,np.log(nu)]
rB=minimize(lambda t:-sb.ll_cpg(t)/ntr,th0,method='L-BFGS-B',options=dict(maxiter=500,maxfun=100000,ftol=1e-14,gtol=1e-8))
llB=-rB.fun*ntr; print('SchemeB CPG ll',llB,rB.nit,time.time()-t0)
# Tweedie start
g0=poisson_irls(Xtr,S[tr],np.log(e[tr]))   # quasi-Poisson mean fit
best=None
for p0 in (1.4,1.6,1.8):
    st=np.r_[g0,np.log((p0-1)/(2-p0)),0.0]
    rT=minimize(lambda t:-sb.ll_tw(t)/ntr,st,method='L-BFGS-B',options=dict(maxiter=1000,maxfun=200000,ftol=1e-14,gtol=1e-8))
    print(' tw start',p0,-rT.fun*ntr,1+1/(1+np.exp(-rT.x[20])),time.time()-t0)
    if best is None or rT.fun<best.fun: best=rT
llT=-best.fun*ntr; thT=best.x; lamT,muT,nuT,pT=sb.tw_map(thT)
LRB=2*(llB-llT); print('Tweedie ll',llT,'p',pT,'nu',nuT,'LR_B',LRB,chi2.sf(LRB,19))
muTx=np.exp(Xte@thT[:20]); gte_tw=e[te]*muTx
R['tweedie']=dict(th=thT,ll=llT,p=float(pT),nu=float(nuT),llB=llB,LRB=LRB,thB=rB.x,gte=gte_tw)
pickle.dump(R,open('step2.pkl','wb'))
