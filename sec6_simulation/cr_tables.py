import numpy as np, json
from info import *
from scipy.linalg import eigh
G=np.array([0.2,0.5,-0.3]);B=np.array([1.0,0.4,-0.2])
out={}
def corr_cond(I):
    d=np.sqrt(np.diag(I)); C=I/np.outer(d,d); ev=np.linalg.eigvalsh(C); return ev.min(), ev.max()/ev.min()
cfgs={'S1':[.25,0,0],'S2':[.20,.15,0],'S3':[.15,.10,.05],'S4':[.05,.30,.05],'S5':[.25,.15,.10]}
for nm,w in cfgs.items():
    w=np.array(w); IB,tot,mean=info_B(G,B,2.5,w,2,M=30); IA=info_A(G,B,2.5,w,2,M=30)
    out[nm]={'IA':IA.tolist(),'IB':IB.tolist(),'chk':[tot,float(np.abs(mean).max())]}
# S6
g6=np.array([-2.78,0.5,-0.3]);w6=np.array([.08,.02])
IB,tot,mean=info_B(g6,B,2.5,w6,1,M=15); IA=info_A(g6,B,2.5,w6,1,M=15)
out['S6']={'IA':IA.tolist(),'IB':IB.tolist(),'chk':[tot,float(np.abs(mean).max())]}
# lambda-bar / eta sweep (k=2, proportional weights), covariate design as in Section 6
sweep=[]
prop=np.array([.5,.33,.17])
for lbar in (0.07,0.2,0.5,1.38):
    g=G.copy(); g[0]=G[0]+np.log(lbar/1.3795)
    for eta in (0.10,0.30,0.50):
        w=eta*prop
        IB,tot,mean=info_B(g,B,2.5,w,2,M=30 if lbar>0.4 else 15); IA=info_A(g,B,2.5,w,2,M=30 if lbar>0.4 else 15)
        rmin,kap=corr_cond(IB)
        m=10000
        sweep.append(dict(lbar=lbar,eta=eta,crA=cr(IA,m).tolist(),crB=cr(IB,m).tolist(),rmin=rmin,kappa=kap,chk=[tot,float(np.abs(mean).max())]))
        print(lbar,eta,'cond',f'{rmin:.2e} {kap:.2e}','CR_B g0',round(cr(IB,m)[0],3),'w0',round(cr(IB,m)[7],3),'chk',round(tot,10))
out['sweep']=sweep
json.dump(out,open('cr.json','w'))
print(out['S6']['chk'])
