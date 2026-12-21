import numpy as np, time, sys, json, warnings
from core import *
from info import info_B
warnings.filterwarnings('ignore')

def one_rep(rng, cfg, m, tests=True, est=True, boot=True):
    gam,bet,nu,w,k = cfg['gam'],cfg['bet'],cfg['nu'],cfg['w'],cfg['k']
    X,S,N = gen_data(rng,m,gam,bet,nu,w,kind=cfg.get('kind','zkip'),r_nb=cfg.get('r_nb'))
    mdl = SchemeB(X,S,k,cfg.get('M',30))
    p = X.shape[1]
    out = {}
    th0,ll0,r0 = mdl.fit(free_w=False)
    thf,llf,rf = mdl.fit_full(th0)
    if llf < ll0:                      # null is feasible
        thf,llf = th0.copy(),ll0
    out['th']=thf.tolist(); out['ll1']=llf; out['ll0']=ll0
    out['LR']=max(2*(llf-ll0),0.0)
    out['conv']=bool(rf.success)
    out['eta']=float(thf[2*p+1:].sum())
    if est:
        H = mdl.hessian(thf)
        J = -H
        try:
            V = np.linalg.inv(J)
            se = np.sqrt(np.diag(V))
            if not np.all(np.isfinite(se)) or np.any(np.diag(V)<=0): raise np.linalg.LinAlgError
            out['se']=se.tolist(); out['pd']=bool(np.all(np.linalg.eigvalsh(J)>0))
        except np.linalg.LinAlgError:
            out['se']=[float('nan')]*len(thf); out['pd']=False
    if tests:
        g0_,b0_,nu0_ = th0[:p],th0[p:2*p],th0[2*p]
        IB,_,_ = info_B(g0_,b0_,nu0_,np.zeros(k+1),k,M=cfg.get('M',30),nx=12,ny=350,px=0.5)
        iw = np.arange(2*p+1, 2*p+1+k+1); ie = np.setdiff1d(np.arange(len(th0)), iw)
        Iee = IB[np.ix_(ie,ie)]; Iwe = IB[np.ix_(iw,ie)]
        It = m*(IB[np.ix_(iw,iw)] - Iwe@np.linalg.solve(Iee,Iwe.T))
        It = 0.5*(It+It.T)
        try:
            wts,crit,_ = chibar_weights_and_crit(It,0.05,10000,np.random.default_rng(rng.integers(1<<31)))
            out['wts']=wts.tolist(); out['crit']=float(crit)
            out['rej_LR']=bool(out['LR']>crit)
        except Exception as e:
            out['wts']=None; out['crit']=float('nan'); out['rej_LR']=None
        out['rej_binom']=bool(out['LR']>{1:4.2306,2:5.4345}.get(k,float('nan')))
        out['rej_chi2']=bool(out['LR']>{1:3.841,2:5.991,3:7.815}[k+1])
        Sn,Tn = laplace_stats(X,S,th0)
        out['Sn']=Sn; out['Tn']=Tn
        if boot:
            # one parametric bootstrap draw from fitted null (warp-speed)
            g,b,nu0 = th0[:p],th0[p:2*p],th0[2*p]
            Xb,Sb,_ = gen_data(rng,m,g,b,nu0,np.zeros(k+1))
            # same covariates as the sample:
            lam=np.exp(X@g); mu=np.exp(X@b); Nb=rng.poisson(lam); Sb=np.zeros(m); pos=Nb>0
            Sb[pos]=rng.gamma(Nb[pos]*nu0, mu[pos]/nu0)
            mb = SchemeB(X,Sb,k,cfg.get('M',30))
            thb,_,_ = mb.fit(th0,free_w=False)
            out['Sn_b'],out['Tn_b'] = laplace_stats(X,Sb,thb)
    return out

CFG = {
 'S3':dict(gam=np.array([0.2,0.5,-0.3]),bet=np.array([1.0,0.4,-0.2]),nu=2.5,w=np.array([0.15,0.10,0.05]),k=2),
}
if __name__=="__main__":
    cfg=CFG['S3']
    for m in (500,2000,8000):
        rng=np.random.default_rng(7)
        t=time.time(); R=6
        res=[one_rep(rng,cfg,m) for _ in range(R)]
        print(m,'sec/rep',(time.time()-t)/R)
        th=np.array([r['th'] for r in res]); print(np.round(th.mean(0),2),np.round(np.array([r['LR'] for r in res]),1), [r['conv'] for r in res])
