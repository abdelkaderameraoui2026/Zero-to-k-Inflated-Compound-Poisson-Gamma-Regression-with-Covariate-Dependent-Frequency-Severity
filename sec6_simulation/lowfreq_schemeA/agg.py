import json,numpy as np
names={0:'S6N',1:'S6',2:'S8'}
for m in (10000,47500):
  for sc in (0,1,2):
    D=[json.loads(l) for l in open(f'res_{sc}_{m}.jsonl')]
    LR=np.array([d['LR'] for d in D]); c=np.array([d['c'] for d in D]); W=np.array([d['w'] for d in D])
    rej=(LR>c).mean()*100; z0=(W[:,0]<1e-6).mean()*100; z1=(W[:,1]<1e-6).mean()*100; inter=((W[:,0]>1e-6)&(W[:,1]>1e-6)).mean()*100
    conv=np.mean([d['conv'] for d in D])*100
    print(f"{m} {names[sc]:4s} R={len(D)} rej={rej:.1f} cbar={c.mean():.3f} w0={W[:,0].mean():.3f} w1={W[:,1].mean():.3f} z0={z0:.1f} z1={z1:.1f} int={inter:.1f} conv={conv:.0f} rho={np.mean([d['rho'] for d in D]):.3f}")
