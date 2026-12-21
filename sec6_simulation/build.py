import os
import numpy as np, re
from mk_sec6 import *
# ---------- numbers for the text
cr3=crv('S3',1000); a3,b3=cr3
ratio_g0=b3[0]/a3[0]; 
E={}
for n in ('S1','S2','S3','S4','S5'):
    for m in SZ: E[(n,m)]=est_stats(load(n,m),TRUE(SCN[n]))
rat=[];ratreg=[]
for n in ('S1','S2','S3','S4','S5'):
    truth=TRUE(SCN[n]);a,b=crv(n,16000)
    for j in range(10):
        if j>=7 and truth[j]==0: continue
        r=E[(n,16000)]['rmse'][j]/b[j]; rat.append(r)
        if j<7: ratreg.append(r)
rat=np.array(rat);ratreg=np.array(ratreg)
def med_ratio(m1,m2,names):
    return np.median(np.concatenate([(E[(n,m1)]['rmse']/E[(n,m2)]['rmse'])[:7] for n in names]))
cp16=lambda names: np.mean([E[(n,16000)]['cp'][:7].mean() for n in names])
valid1k=[E[(n,1000)]['valid'] for n in ('S1','S2','S3','S4','S5')]
SW=lambda lb,eta: [x for x in CR['sweep'] if x['lbar']==lb and abs(x['eta']-eta)<1e-9][0]
sc_dev=4.2e-4
K=dict(
 ratio_g0=f'{ratio_g0:.1f}',
 crb_g0_1000=f(b3[0],3), cra_g0_1000=f(a3[0],3),
 nrat=str(len(rat)), medrat=f'{np.median(rat):.2f}', minrat=f'{rat.min():.2f}', maxrat=f'{rat.max():.2f}',
 nreg=str(len(ratreg)), nreg90=str(int((ratreg>=0.9).sum())), medreg=f'{np.median(ratreg):.2f}',
 rt4_16=f'{med_ratio(4000,16000,("S1","S2","S3","S4")):.2f}', rt1_4=f'{med_ratio(1000,4000,("S1","S2","S3","S4")):.2f}',
 rt4_16_S5=f'{med_ratio(4000,16000,("S5",)):.2f}',
 cp16_14=f'{cp16(("S1","S2","S3","S4")):.1f}', cp16_5=f'{cp16(("S5",)):.1f}',
 cp1k_lo=f'{min(E[(n,1000)]["cp"][:7].mean() for n in ("S1","S2","S3","S4","S5")):.1f}',
 valid_lo=f'{100*min(valid1k):.0f}', valid_hi=f'{100*max(valid1k):.0f}',
 S5_g0_cp=f'{E[("S5",16000)]["cp"][0]:.1f}',
 S5_rat_g0=f'{E[("S5",16000)]["rmse"][0]/crv("S5",16000)[1][0]:.2f}',
 S3_rmse_g0_16=f(E[('S3',16000)]['rmse'][0],3), S3_crb_g0_16=f(crv('S3',16000)[1][0],3),
 S2_hit16=f'{100*np.mean(np.array([r["th"] for r in load("S2",16000)])[:,9]<1e-8):.0f}',
 S3_hit2=' / '.join(f'{100*np.mean(np.array([r["th"] for r in load("S3",m)])[:,9]<1e-8):.1f}' for m in SZ),
 eta_ridge_S5=f'{100*np.mean([r["eta"]>0.9 for r in load("S5",1000)]):.1f}',
 eta_ridge_S6=f'{100*np.mean([r["eta"]>0.9 for r in load("S6",10000)]):.1f}',
 size_LR=' / '.join(f'{SIZE[m]["t"]["LR"]:.1f}' for m in SZ),
 size_bin=' / '.join(f'{SIZE[m]["t"]["bin"]:.1f}' for m in SZ),
 size_chi=f'{SIZE[16000]["t"]["chi2"]:.1f}',
 hit0=' / '.join(f'{100*SIZE[16000]["hit"][j]:.0f}' for j in range(3)),
 nz=f'{SIZE[16000]["nz"]:.2f}', ez=f'{SIZE[16000]["ez"]:.2f}',
 sizeS=' / '.join(f'{SIZE[m]["t"]["S"]:.1f}' for m in SZ), sizeT=' / '.join(f'{SIZE[m]["t"]["T"]:.1f}' for m in SZ),
 g0_lo=f(SW(1.38,0.1)['crB'][0],2), g0_hi=f(SW(0.07,0.1)['crB'][0],1),
 g0_e1=f(SW(1.38,0.1)['crB'][0],2), g0_e5=f(SW(1.38,0.5)['crB'][0],2),
 w0_e1=f(SW(1.38,0.1)['crB'][7],3), w0_e5=f(SW(1.38,0.5)['crB'][7],3),
 k_hi='$'+sci(SW(0.07,0.1)['kappa'])+'$', k_lo='$'+sci(SW(1.38,0.1)['kappa'])+'$',
 k_e1='$'+sci(SW(1.38,0.1)['kappa'])+'$', k_e5='$'+sci(SW(1.38,0.5)['kappa'])+'$',
 w0_07=f(SW(0.07,0.3)['crB'][7],1),
 lf_w0_cr=f(crv('S6',47500)[1][7],2), lf_w0_rmse=f(LF[47500]['rmse'][7],2), lf_w0_mae=f(LF[47500]['mae'][7],2),
 lf_LR6=f'{LT[("S6",10000)]["LR"]:.1f} and {LT[("S6",47500)]["LR"]:.1f}',
 lf_LRN=f'{LT[("S6N",10000)]["LR"]:.1f} and {LT[("S6N",47500)]["LR"]:.1f}',
 lf_LR8=f'{LT[("S8",10000)]["LR"]:.1f} and {LT[("S8",47500)]["LR"]:.1f}',
 lf_T6N=f'{LT[("S6N",47500)]["T"]:.1f}',
 lf_wts_N=' , '.join(f'{x:.3f}' for x in LT[('S6N',47500)]['wts']),
 lf_wts_6=' , '.join(f'{x:.3f}' for x in LT[('S6',47500)]['wts']),
 S7_LR=' / '.join(f'{PW[("S7",m)]["LR"]:.1f}' for m in SZ),
 S7_T=' / '.join(f'{PW[("S7",m)]["T"]:.1f}' for m in SZ),
 S7_S=' / '.join(f'{PW[("S7",m)]["S"]:.1f}' for m in SZ),
 S7_eta=f'{np.median([r["eta"] for r in load("S7",16000)]):.2f}',
 S3_LR16=f'{PW[("S3",16000)]["LR"]:.1f}', S3_S16=f'{PW[("S3",16000)]["S"]:.1f}', S3_T16=f'{PW[("S3",16000)]["T"]:.1f}',
 S1_LR16=f'{PW[("S1",16000)]["LR"]:.1f}', S1_S16=f'{PW[("S1",16000)]["S"]:.1f}', S1_T16=f'{PW[("S1",16000)]["T"]:.1f}',
 S5_LR16=f'{PW[("S5",16000)]["LR"]:.1f}', S5_S16=f'{PW[("S5",16000)]["S"]:.1f}', S5_T16=f'{PW[("S5",16000)]["T"]:.1f}',
 S4_LR1=f'{PW[("S4",1000)]["LR"]:.1f}', S4_S1=f'{PW[("S4",1000)]["S"]:.1f}', S4_T1=f'{PW[("S4",1000)]["T"]:.1f}',
 S2_T4=f'{PW[("S2",4000)]["T"]:.1f}', S2_LR4=f'{PW[("S2",4000)]["LR"]:.1f}',
 pos10=f'{808:,}'.replace(',','\\,'), pos47='3\\,838',
 scdev='4\\times10^{-4}',
 T1=T1,T2=T2,T3=T3,T4=T4,T5=T5,T6a=T6a,T6b=T6b,
)

from tabA import *
_A={(n,m):statsA(n,m) for n in ('S3','S5','S6') for m in SZ+[10000,47500] if os.path.exists(f'resultsA/{n}_{m}.jsonl')}
_B={(n,m):est_stats(load(n,m),TRUE(SCN[n])) for (n,m) in _A}
_rat=lambda n,m:_B[(n,m)]['rmse']/_A[(n,m)]['rmse']
_rA=np.r_[[_A[(n,16000)]['rmse']/crv(n,16000)[0] for n in ('S3','S5')]].ravel()
_allr=np.r_[_rat('S3',16000),_rat('S5',16000)]
KA=dict(TA=tab_A(),rA_lo=f'{_rA.min():.2f}',rA_hi=f'{_rA.max():.2f}',
 cpA_lo=f"{min(np.nanmin(_A[(n,16000)]['cp']) for n in ('S3','S5')):.1f}",
 rBA_S3=f"{np.median(_rat('S3',16000)):.1f}",rBA_S5=f"{np.median(_rat('S5',16000)):.1f}",
 rBA_lo=f'{_allr.min():.1f}',rBA_hi=f'{_allr.max():.1f}',rBA_g=f"{max(_rat('S3',16000)[:3].max(),_rat('S5',16000)[:3].max()):.1f}",
 rBA_all=f'{np.median(_allr):.1f}',
 A6_g0=f"{_A[('S6',47500)]['rmse'][0]:.2f}",B6_g0=f"{_B[('S6',47500)]['rmse'][0]:.2f}",
 A6_w0=f"{_A[('S6',47500)]['rmse'][7]:.2f}",B6_w0=f"{_B[('S6',47500)]['rmse'][7]:.2f}",
 A6_valid=f"{100*_A[('S6',47500)]['valid']:.0f}",A6_cpw0=f"{_A[('S6',47500)]['cp'][7]:.0f}",A6_cpw1=f"{_A[('S6',47500)]['cp'][8]:.0f}")
K.update(KA)
tpl=open('sec6_template.tex').read()
for k,v in K.items(): tpl=tpl.replace('@@'+k+'@@',str(v))
left=re.findall('@@[A-Za-z0-9_]+@@',tpl); assert not left,left
open('sec6_new.tex','w').write(tpl)
print('ok',len(tpl))
