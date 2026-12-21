import numpy as np, json, glob, os
from scipy.stats import chi2
TRUE=lambda cfg: np.r_[cfg['gam'],cfg['bet'],cfg['nu'],cfg['w']]
def load(name,m):
    f=f'results/{name}_{m}.jsonl'
    if not os.path.exists(f): return []
    rs=[json.loads(l) for l in open(f)]
    return [r for r in rs if 'error' not in r]
def est_stats(rs,truth):
    th=np.array([r['th'] for r in rs]); se=np.array([r['se'] for r in rs]) if 'se' in rs[0] else None
    err=th-truth
    out=dict(R=len(rs),bias=err.mean(0),rmse=np.sqrt((err**2).mean(0)),mae=np.median(np.abs(err),0))
    if se is not None:
        valid=np.all(np.isfinite(se),1)&np.array([r['pd'] for r in rs])
        out['valid']=valid.mean()
        cov=(np.abs(err)<=1.96*se)
        out['cp']=100*np.array([cov[valid,j].mean() if valid.any() else np.nan for j in range(th.shape[1])])
    out['eta_hi']=np.mean(th[:,-3:].sum(1)>0.9) if th.shape[1]==10 else np.mean(th[:,-2:].sum(1)>0.9)
    return out
def test_stats(rs):
    n=len(rs)
    out=dict(R=n)
    out['LR']=100*np.mean([r['rej_LR'] for r in rs])
    out['bin']=100*np.mean([r['rej_binom'] for r in rs])
    out['chi2']=100*np.mean([r['rej_chi2'] for r in rs])
    for a in ('S','T'):
        x=np.array([r[a+'n'] for r in rs]); y=np.array([r[a+'n_b'] for r in rs])
        out[a]=100*np.mean(x>np.quantile(y,0.95))
    out['wts']=np.mean([r['wts'] for r in rs],0)
    out['crit']=np.mean([r['crit'] for r in rs])
    out['LR0']=100*np.mean([r['LR']<1e-9 for r in rs])
    return out
