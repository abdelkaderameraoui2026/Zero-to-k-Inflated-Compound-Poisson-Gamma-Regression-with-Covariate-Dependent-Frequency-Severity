import pickle, numpy as np, sys
sys.argv=['x']
exec(open('cv10.py').read().split("if __name__")[0])
R=pickle.load(open('step2.pkl','rb')); OUT,PRED=pickle.load(open('ml.pkl','rb'))
tr,te=R['tr'],R['te']; b=R['beta']; mu=np.exp(X@b); ntr=len(tr)
out={}
bte=tweedie_glm(Xe[tr],S[tr],e[tr]); out['TwGLM-e']=dict(M=metrics(S[te],e[te]*np.exp(Xe[te]@bte),e[te]),coef=bte[-1],pred=e[te]*np.exp(Xe[te]@bte))
out['TweedieXGB']=dict(M=metrics(S[te],PRED['TweedieXGB'],e[te]),pred=PRED['TweedieXGB'])
th,up=z1_we_fit(X[tr],N[tr],e[tr]); EN,llte=z1_we_parts(th,up,X[te],e[te],N[te]); _,lltr=z1_we_parts(th,up,X[tr],e[tr],N[tr])
df=len(th); out['Z1IPG-w(e)']=dict(M=metrics(S[te],EN*mu[te],e[te]),ll=lltr,llte=llte,df=df,aic=-2*lltr+2*df,bic=-2*lltr+df*np.log(ntr),th=th[-4:],pred=EN*mu[te])
g,W=unpack_eval(th,X[te],e[te],X.shape[1]); out['Z1IPG-w(e)']['wq']=np.quantile(W,[.1,.5,.9],axis=0)
# bootstrap SE of the hold-out Gini index (same resamples as evalm.py: default_rng(7), 1000 draws)
rng=np.random.default_rng(7); n=len(te); idx=[rng.integers(0,n,n) for _ in range(1000)]
for k in out:
    g=out[k]['pred']; out[k]['M']['gini_se']=float(np.std([ordered_gini(S[te][i],g[i],e[te][i])[0] for i in idx],ddof=1))
for k,v in out.items(): print(k,{a:(np.round(b_,4) if not isinstance(b_,dict) else {c:round(d,4) for c,d in b_.items()}) for a,b_ in v.items()})
pickle.dump(out,open('newrows.pkl','wb'))
