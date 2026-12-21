import numpy as np, json, os, sys, time, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
from sim import one_rep

G=np.array([0.2,0.5,-0.3]);B=np.array([1.0,0.4,-0.2])
HI=dict(gam=G,bet=B,nu=2.5,k=2,M=20)
SCN={
 'S0':dict(HI,w=np.zeros(3),est=False,sizes=[1000,4000,16000],id=0),
 'S1':dict(HI,w=np.array([.25,0,0]),est=True,sizes=[1000,4000,16000],id=1),
 'S2':dict(HI,w=np.array([.20,.15,0]),est=True,sizes=[1000,4000,16000],id=2),
 'S3':dict(HI,w=np.array([.15,.10,.05]),est=True,sizes=[1000,4000,16000],id=3),
 'S4':dict(HI,w=np.array([.05,.30,.05]),est=True,sizes=[1000,4000,16000],id=4),
 'S5':dict(HI,w=np.array([.25,.15,.10]),est=True,sizes=[1000,4000,16000],id=5),
 'S6':dict(gam=np.array([-2.78,0.5,-0.3]),bet=B,nu=2.5,k=1,M=12,w=np.array([.08,.02]),est=True,sizes=[10000,47500],id=6),
 'S6N':dict(gam=np.array([-2.78,0.5,-0.3]),bet=B,nu=2.5,k=1,M=12,w=np.zeros(2),est=False,sizes=[10000,47500],id=8),
 'S8':dict(gam=np.array([-2.78,0.5,-0.3]),bet=B,nu=2.5,k=1,M=12,w=np.zeros(2),kind='nb2',r_nb=4.0,est=False,sizes=[10000,47500],id=9),
 'S7':dict(HI,w=np.zeros(3),kind='nb2',r_nb=4.0,est=False,sizes=[1000,4000,16000],id=7),
}
def job(args):
    name,m,r0,r1=args
    cfg=SCN[name]; out=[]
    for r in range(r0,r1):
        rng=np.random.default_rng([20261219,cfg['id'],m,r])
        t=time.time()
        try:
            o=one_rep(rng,cfg,m,tests=True,est=cfg['est'])
        except Exception as e:
            o={'error':repr(e)}
        o['rep']=r;o['sec']=time.time()-t;out.append(o)
    return name,m,out

if __name__=="__main__":
    Rmax=int(sys.argv[1]); blk=int(sys.argv[2]); only=sys.argv[3].split(',') if len(sys.argv)>3 else list(SCN)
    os.makedirs('results',exist_ok=True)
    tasks=[]
    for r0 in range(0,Rmax,blk):
        for name in only:
            for m in SCN[name]['sizes']:
                tasks.append((name,m,r0,min(r0+blk,Rmax)))
    t0=time.time()
    with Pool(2) as pool:
        for name,m,out in pool.imap(job,tasks):
            with open(f'results/{name}_{m}.jsonl','a') as f:
                for o in out: f.write(json.dumps(o)+'\n')
            print(f'{time.time()-t0:8.0f}s {name} m={m} +{len(out)}',flush=True)
