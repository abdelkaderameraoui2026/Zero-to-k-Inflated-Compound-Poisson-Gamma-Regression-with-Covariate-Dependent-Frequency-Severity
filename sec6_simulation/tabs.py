import numpy as np, json
from agg import *
from run import SCN
CR=json.load(open('cr.json'))
SZ=[1000,4000,16000]
PN=[r'\gamma_0',r'\gamma_1',r'\gamma_2',r'\beta_0',r'\beta_1',r'\beta_2',r'\nu',r'w_0',r'w_1',r'w_2']
def f(x,d=3):
    return '--' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
def crv(name,m):
    IA=np.array(CR[name]['IA']);IB=np.array(CR[name]['IB'])
    return np.sqrt(np.diag(np.linalg.inv(IA))/m),np.sqrt(np.diag(np.linalg.inv(IB))/m)

def tab_mle(names=('S3','S5')):
    cfgs={n:SCN[n] for n in names}
    rows=[]
    Rs=[]
    for n in names:
        truth=TRUE(cfgs[n]); E={m:est_stats(load(n,m),truth) for m in SZ}
        Rs+= [E[m]['R'] for m in SZ]
        for j,p in enumerate(PN):
            tv=truth[j]
            cells=[]
            for m in SZ:
                e=E[m]; cells+= [f(e['bias'][j]),f(e['rmse'][j]),f(e['cp'][j],1)]
            lead=f'\\multirow{{10}}{{*}}{{{n}}}' if j==0 else ''
            rows.append(f'{lead} & ${p}={tv:g}$ & '+' & '.join(cells)+r' \\')
        rows.append(r'\midrule')
    return '\n'.join(rows[:-1]),Rs

def tab_cr(names=('S3','S5'),idx=(0,7,8,9)):
    rows=[]
    for n in names:
        truth=TRUE(SCN[n]); E={m:est_stats(load(n,m),truth) for m in SZ}
        for t,j in enumerate(idx):
            cells=[]
            for m in SZ:
                a,b=crv(n,m); cells+= [f(a[j]),f(b[j]),f(E[m]['rmse'][j])]
            lead=f'\\multirow{{{len(idx)}}}{{*}}{{{n}}}' if t==0 else ''
            rows.append(f'{lead} & ${PN[j]}$ & '+' & '.join(cells)+r' \\')
        rows.append(r'\midrule')
    return '\n'.join(rows[:-1])

def tab_power(names=('S0','S1','S2','S3','S4','S5','S7')):
    rows=[];info={}
    for n in names:
        cells=[];Rs=[]
        for m in SZ:
            t=test_stats(load(n,m)); Rs.append(t['R']); info[(n,m)]=t
            cells+= [f(t['LR'],1),f(t['S'],1),f(t['T'],1)]
        wt=SCN[n]['w']
        lab=f'({",".join(f"{x:g}" for x in wt)})' if n!='S7' else r'NB2, $r=4$'
        rows.append(f'{n} & ${lab}$ & '+' & '.join(cells)+r' \\' if n!='S7' else f'{n} & {lab} & '+' & '.join(cells)+r' \\')
    return '\n'.join(rows),info
