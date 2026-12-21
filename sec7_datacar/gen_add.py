import pickle,numpy as np
E=pickle.load(open('eval2.pkl','rb')); L=pickle.load(open('llpair.pkl','rb')); M,P=E['M'],E['pairs']; O1,O2=E['O1'],E['O2']
def num(x,d=1): return f'{x:,.{d}f}'.replace(',','\\,').replace('-','$-$')
def gi(nm): return f"{100*M[nm]['gini']:.1f}"
def pr(a,b):
    d,l,u=P[(a,b)]; s='^{*}' if (l>0 or u<0) else ''
    return f"${100*d:+.1f}$ & $[{100*l:+.1f},{100*u:+.1f}]{s}$"
rowsA=[]
names={-1:'XGB-CPG (Tweedie family)',0:r'XGB-$Z_0$IPG',1:r'XGB-$Z_1$IPG',2:r'XGB-$Z_2$IPG'}
nmA={-1:'XGB-CPG (A)',0:'XGB-Z0IPG (A)',1:'XGB-Z1IPG (A)',2:'XGB-Z2IPG (A)'}
for k in (-1,0,1,2):
    o=O1[f'A{k}']; nm=nmA[k]; ll=L['A']['tot'][k]
    dll='-- & --' if k==-1 else '$%+.1f$ & $[%+.1f,%+.1f]$'%L['A'][(k,-1)][:3]
    w=', '.join(f'{x:.3f}' for x in o['w']) if len(o['w']) else '--'
    rowsA.append(f"{names[k]} & {num(ll)} & {dll} & {gi(nm)} & {M[nm]['dev']:.2f} & {o['depth']}/{o['lr']}/{o['rounds']} & {w} \\\\")
rowsA.append(r'\midrule'); tw='Tweedie XGBoost (reg:tweedie)'
rowsA.append(f"Tweedie XGBoost (\\texttt{{reg:tweedie}}) & -- & -- & -- & {gi(tw)} & {M[tw]['dev']:.2f} & -- & -- \\\\")
rowsB=[]
nmB={-1:'EM-Tweedie (B)',0:'EM-Z0IPG (B)',1:'EM-XGBoost Z1IPG (B)',2:'EM-XGBoost Z2IPG (B)'}; lab={-1:'EM--Tweedie (CPG)',0:r'EM-XGBoost $Z_0$IPG',1:r'EM-XGBoost $Z_1$IPG',2:r'EM-XGBoost $Z_2$IPG'}
for k in (-1,0,1,2):
    o=O2[f'EM{k}']; ll=L['B']['tot'][k]
    dll='-- & --' if k==-1 else '$%+.1f$ & $[%+.1f,%+.1f]$'%L['B'][(k,-1)][:3]
    w=', '.join(f'{x:.3f}' for x in o['Wmean'][:-1]) if k>=0 else '--'
    rowsB.append(f"{lab[k]} & {num(ll)} & {dll} & {gi(nmB[k])} & {M[nmB[k]]['dev']:.2f} & {o['depth']}/{o['iters']} & {o['nu']:.3f} & {w} \\\\")
tw_='Tweedie XGBoost (reg:tweedie)'
pl=[('XGB-Z1IPG (A)','XGB-CPG (A)',r'XGB-$Z_1$IPG (A)','XGB-CPG (A)'),('XGB-Z1IPG (A)',tw_,r'XGB-$Z_1$IPG (A)',r'Tweedie XGBoost'),
    ('XGB-CPG (A)',tw_,'XGB-CPG (A)','Tweedie XGBoost'),('XGB-Z2IPG (A)','XGB-Z1IPG (A)',r'XGB-$Z_2$IPG (A)',r'XGB-$Z_1$IPG (A)'),
    ('EM-XGBoost Z1IPG (B)','EM-Tweedie (B)',r'EM-XGBoost $Z_1$IPG (B)','EM--Tweedie (B)'),('EM-XGBoost Z1IPG (B)',tw_,r'EM-XGBoost $Z_1$IPG (B)','Tweedie XGBoost'),
    ('EM-Tweedie (B)',tw_,'EM--Tweedie (B)','Tweedie XGBoost'),('EM-XGBoost Z1IPG (B)','XGB-Z1IPG (A)',r'EM-XGBoost $Z_1$IPG (B)',r'XGB-$Z_1$IPG (A)')]
a=L['A'][(1,-1)]; b=L['B'][(1,-1)]; dG=P[('XGB-Z1IPG (A)','XGB-CPG (A)')]; dB=P[('EM-XGBoost Z1IPG (B)','EM-Tweedie (B)')]; dT=P[('XGB-Z1IPG (A)',tw_)]
tpl=open('add_template.tex').read()
rep=dict(ROWSA="\n".join(rowsA),ROWSB="\n".join(rowsB),ROWSP="\n".join(f"{x} & {y} & {pr(c,d)} \\\\" for c,d,x,y in pl),
 a0=f'{a[0]:.1f}',a1=f'{a[1]:.1f}',a2=f'{a[2]:.1f}',az=f'{a[3]:.1f}',d21=f"${L['A'][(2,1)][0]:+.1f}$",
 w0=f"{O1['A1']['w'][0]:.2f}",w1=f"{O1['A1']['w'][1]:.3f}",
 gd=f'{100*dG[0]:.1f}',gl=f'{100*dG[1]:+.1f}',gu=f'{100*dG[2]:+.1f}',td=f'{-100*dT[0]:.1f}',tl=f'{100*dT[1]:+.1f}',tu=f'{100*dT[2]:+.1f}',
 bd=f'{100*dB[0]:.1f}',bl=f'{100*dB[1]:+.1f}',bu=f'{100*dB[2]:+.1f}',b0=f'{b[0]:.1f}',b1=f'{b[1]:+.1f}',b2=f'{b[2]:+.1f}')
for k_,v_ in rep.items(): tpl=tpl.replace('@@'+k_+'@@',v_)
assert '@@' not in tpl
open('sec7_boost_addendum.tex','w').write(tpl); print('ok')
