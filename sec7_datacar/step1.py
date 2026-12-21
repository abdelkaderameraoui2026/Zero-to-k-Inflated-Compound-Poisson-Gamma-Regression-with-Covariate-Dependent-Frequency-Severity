import numpy as np, pickle, time, sys
from lib import *
d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values
tr,te=split(len(d)); print(len(tr),len(te),'N>=2 train',(N[tr]>=2).sum(),'test',(N[te]>=2).sum(), 'Sbar all',S.mean())
print('pos train',(N[tr]>0).sum(),'p',X.shape[1])
Xtr,Xte=X[tr],X[te]
b,nu,llS=gamma_severity(Xtr,N[tr],S[tr]); print('nu',nu,'llS',llS,'sev params',len(b)+1)
llS_te=sev_ll(Xte,N[te],S[te],b,nu)
R={'names':names,'tr':tr,'te':te,'beta':b,'nu':nu,'llS_tr':llS,'llS_te':llS_te}
fits={}
specs=[('CPG','pois',None),('NB2','nb2',None),('GP','gp',None),('Hurdle','hurdle',None),('ZIPG0','z',0),('Z1IPG','z',1),('Z2IPG','z',2)]
for nm,kind,k in specs:
    t=time.time(); f=Freq(kind,Xtr,N[tr],e[tr],k); th,ll=f.fit()
    ft=Freq(kind,Xte,N[te],e[te],k); llte=ft.loglik(th)
    df=len(th); n=len(tr)
    gte=f.mean(th,Xte,e[te])*np.exp(Xte@b)
    fits[nm]=dict(kind=kind,k=k,th=th,ll=ll,llte=llte,df=df,aic=-2*ll+2*df,bic=-2*ll+df*np.log(n),gte=gte)
    print(nm,df,round(ll,1),round(llte,1),round(-2*ll+2*df,1),round(-2*ll+df*np.log(n),1),round(time.time()-t,1),flush=True)
R['fits']=fits
pickle.dump(R,open('step1.pkl','wb'))
