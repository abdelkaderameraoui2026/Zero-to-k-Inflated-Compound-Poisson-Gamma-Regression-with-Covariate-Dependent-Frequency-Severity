import numpy as np, json
from scipy.stats import chi2
from tabs import *
K={}
def sci(x):
    e=int(np.floor(np.log10(abs(x)))); mnt=x/10**e
    return f'{mnt:.1f}\\!\\times\\!10^{{{e}}}'
# ------------------------------------------------ table 1: estimation
t1,Rs=tab_mle(); T1=t1
# ------------------------------------------------ table 2: CR
T2=tab_cr()
# ------------------------------------------------ table 3: sweep
rows=[]
sw=CR['sweep']
for lb in (1.38,0.5,0.2,0.07):
    cells=[]
    for eta in (0.10,0.30,0.50):
        s=[x for x in sw if x['lbar']==lb and abs(x['eta']-eta)<1e-9][0]
        cells+= [f(s['crB'][0],2),f(s['crB'][7],2),'$'+sci(s['kappa'])+'$']
    rows.append(f'{lb:g} & '+' & '.join(cells)+r' \\')
T3='\n'.join(rows)
# ------------------------------------------------ table 4: size
rows=[]
SIZE={}
for m in SZ:
    rs=load('S0',m); t=test_stats(rs); w=t['wts']
    th=np.array([r['th'] for r in rs]); nz=(th[:,7:]<1e-8).sum(1).mean(); ez=3-w@np.arange(4)
    asym_b=sum(x*chi2.sf(5.4345,r) for r,x in enumerate(w) if r>0)*100
    asym_c=sum(x*chi2.sf(7.815,r) for r,x in enumerate(w) if r>0)*100
    SIZE[m]=dict(t=t,nz=nz,ez=ez,asym_b=asym_b,asym_c=asym_c,hit=(th[:,7:]<1e-8).mean(0))
    rows.append(f'{m} & '+' & '.join(f(x,3) for x in w)+f' & {t["crit"]:.2f} & {t["LR"]:.1f} & {t["bin"]:.1f} & {t["chi2"]:.1f} & {nz:.2f} / {ez:.2f} \\\\')
w_inf=SIZE[16000]['t']['wts']
rows.append(r'\midrule')
rows.append(f'asymptotic & '+' & '.join(f(x,3) for x in w_inf)+f' & -- & 5.0 & {SIZE[16000]["asym_b"]:.1f} & {SIZE[16000]["asym_c"]:.1f} & -- \\\\')
T4='\n'.join(rows)
# ------------------------------------------------ table 5: power
T5,PW=tab_power()
# ------------------------------------------------ table 6: low frequency
Z6=[10000,47500]
rows=[]
LF={}
truth=TRUE(SCN['S6']); names6=[r'\gamma_0',r'\gamma_1',r'\gamma_2',r'\beta_0',r'\beta_1',r'\beta_2',r'\nu',r'w_0',r'w_1']
for m in Z6:
    LF[m]=est_stats(load('S6',m),truth)
for j in (0,1,6,7,8):
    cells=[]
    for m in Z6:
        a,b=crv('S6',m); e=LF[m]
        cells+= [f(a[j],3),f(b[j],3),f(e['rmse'][j],3),f(e['mae'][j],3),f(e['cp'][j],1)]
    rows.append(f'${names6[j]}={truth[j]:g}$ & '+' & '.join(cells)+r' \\')
T6a='\n'.join(rows)
rows=[]
LT={}
for nm,lab in (('S6N','$H_0$: $\\mathbf w=\\mathbf 0$'),('S6','$\\mathbf w=(0.08,0.02)$'),('S8','NB2, $r=4$')):
    cells=[]
    for m in Z6:
        t=test_stats(load(nm,m)); LT[(nm,m)]=t
        cells+=[f(t['LR'],1),f(t['S'],1),f(t['T'],1)]
    rows.append(f'{nm} & {lab} & '+' & '.join(cells)+r' \\')
T6b='\n'.join(rows)
json.dump({'ok':1},open('tmp.json','w'))
if __name__=="__main__":
    print(T4);print(T6a);print(T6b);print(T3)
