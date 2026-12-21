import json,numpy as np
from tabs import *
def loadA(n,m):
    return [json.loads(l) for l in open(f'resultsA/{n}_{m}.jsonl')]
def statsA(n,m):
    rs=loadA(n,m); t=TRUE(SCN[n]); th=np.array([r['th'] for r in rs]); se=np.array([r['se'] for r in rs]); pd=np.array([r['pd'] for r in rs])
    err=th-t; cp=np.array([100*np.mean(abs(err[pd,j])<=1.96*se[pd,j]) if pd.any() else np.nan for j in range(len(t))])
    return dict(R=len(rs),rmse=np.sqrt((err**2).mean(0)),bias=err.mean(0),cp=cp,valid=pd.mean())
def tab_A(names=('S3','S5')):
    rows=[]
    for n in names:
        tr=TRUE(SCN[n]); A={m:statsA(n,m) for m in SZ}; B={m:est_stats(load(n,m),tr) for m in SZ}
        for j,p in enumerate(PN):
            cells=[]
            for m in SZ: cells+=[f(A[m]['rmse'][j]),f(B[m]['rmse'][j]),f(B[m]['rmse'][j]/A[m]['rmse'][j],2),f(A[m]['cp'][j],1)]
            lead=f'\\multirow{{10}}{{*}}{{{n}}}' if j==0 else ''
            rows.append(f'{lead} & ${p}$ & '+' & '.join(cells)+r' \\')
        rows.append(r'\midrule')
    return '\n'.join(rows[:-1])
if __name__=="__main__":
    print(tab_A())
    for n in ('S3','S5'):
        for m in SZ:
            a=statsA(n,m);b=est_stats(load(n,m),TRUE(SCN[n]))
            print(n,m,'ratio B/A median',np.median(b['rmse']/a['rmse']).round(2),'min',(b['rmse']/a['rmse']).min().round(2),'max',(b['rmse']/a['rmse']).max().round(2),'valid',a['valid'], 'cpA range',np.nanmin(a['cp']),np.nanmax(a['cp']))
    for m in (10000,47500):
        a=statsA('S6',m);b=est_stats(load('S6',m),TRUE(SCN['S6']));print('S6',m,np.round(a['rmse'],3),np.round(b['rmse'],3),np.round(a['cp'],0),a['valid'])
    # ratio of RMSE_A to CR_A at 16000
    for n in ('S3','S5'):
        a=statsA(n,16000); ca,cb=crv(n,16000); print(n,'RMSE_A/CR_A',np.round(a['rmse']/ca,2))
