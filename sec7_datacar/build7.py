import numpy as np, pickle, re, warnings
warnings.filterwarnings('ignore')
from scipy.stats import chi2
from lib import *
R=pickle.load(open('step2.pkl','rb')); E=pickle.load(open('eval.pkl','rb')); OUT,PRED=pickle.load(open('ml.pkl','rb'))
_O1,_P1=pickle.load(open('ex1c.pkl','rb')); _o=_O1['A-1']; OUT['CPGXGB']=dict(depth=_o['depth'],lr=_o['lr'],rounds=_o['rounds'],ll_te=_o['ll_te'],ll_tr=_o['ll_tr'],sev=_O1['sev'])
SH=pickle.load(open('shap.pkl','rb')); TP=pickle.load(open('tp.pkl','rb'))
d=load(); X,names=design(d); N=d.numclaims.values; S=d.claimcst0.values; e=d.exposure.values; tr,te=R['tr'],R['te']
F=R['fits']; M=E['M']; ntr=len(tr)
def f(x,dg=1): return f'{x:.{dg}f}'
def num(x,dg=1):
    s=f'{abs(x):,.{dg}f}'.replace(',','\\,'); return ('$-$' if x<0 else '')+s
def sci(x): 
    ex=int(np.floor(np.log10(x))); return f'{x/10**ex:.1f}\\times10^{{{ex}}}'
# ---------------- main table
rows=[]
def mrow(label,key,df=None,fk=None,ll=None,lt=None,bold=()):
    m=M[key]; 
    a=f(-2*ll+2*df) if fk else '---'; bb=f(-2*ll+df*np.log(ntr)) if fk else '---'
    c=[label, str(df) if df else '---', num(ll) if ll is not None else '---', a, bb, num(lt) if lt is not None else '---', f(m['rmse'],2), f(m['dev'],2), f(100*m['gini'],1)+f' ({100*m["gini_se"]:.1f})']
    return c
rowsI=[mrow('Classical Tweedie GLM ($\\hat p=%.2f$)'%R['tweedie']['p'],'Tweedie GLM')]
spec=[('Uninflated CPG ($\\mathbf w=\\mathbf 0$)','CPG'),('Negative Binomial (NB2)--Gamma','NB2'),('Generalized Poisson--Gamma','GP'),('Hurdle Poisson--Gamma','Hurdle'),('ZIPG ($k=0$, homogeneous $w_0$)','ZIPG0'),('$\\ZkIPG$ ($k=1$, homogeneous $w_0,w_1$)','Z1IPG'),('$\\ZkIPG$ ($k=2$, homogeneous $w_0,w_1,w_2$)','Z2IPG')]
rowsII=[mrow(l,k,F[k]['df'],True,F[k]['ll'],F[k]['llte']) for l,k in spec]
rowsIII=[mrow('XGBoost Poisson--Gamma, no inflation ($\\mathbf w=\\mathbf 0$)','CPGXGB',ll=OUT['CPGXGB']['ll_tr'],lt=OUT['CPGXGB']['ll_te']),
         mrow('Hybrid EM--XGBoost $\\ZkIPG$ ($k=0$)','Hyb0',ll=OUT['Hyb0']['ll_tr'],lt=OUT['Hyb0']['ll_te']),
         mrow('Poisson-XGBoost $\\times$ Gamma GLM','PoissonXGB',ll=OUT['PoissonXGB']['ll_tr'],lt=OUT['PoissonXGB']['ll_te']),
         mrow('Multinomial-XGBoost $\\{0,1,2+\\}\\times$ Gamma','MultiXGB'),
         mrow('Hybrid EM--XGBoost $\\ZkIPG$ ($k=1$)','Hyb1',ll=OUT['Hyb1']['ll_tr'],lt=OUT['Hyb1']['ll_te']),
         mrow('Hybrid EM--XGBoost $\\ZkIPG$ ($k=2$)','Hyb2',ll=OUT['Hyb2']['ll_tr'],lt=OUT['Hyb2']['ll_te'])]
def fmt(r): return ' & '.join(r)+' \\\\'
T_main='\\multicolumn{9}{l}{\\emph{Panel I: Scheme~B aggregate-cost models ($S_i$ only)}} \\\\\n'+'\n'.join(map(fmt,rowsI))+'\n\\midrule\n\\multicolumn{9}{l}{\\emph{Panel II: Scheme~A parametric frequency $\\times$ Gamma GLM severity}} \\\\\n'+'\n'.join(map(fmt,rowsII))+'\n\\midrule\n\\multicolumn{9}{l}{\\emph{Panel III: Scheme~A tree-boosted frequency $\\times$ Gamma GLM severity}} \\\\\n'+'\n'.join(map(fmt,rowsIII))
# ---------------- wald table
W=R['wald']; rows=[]
for nm,g,b,dl,z in zip(names[1:],W['gamma'],W['beta'],W['delta'],W['z']):
    nm2=nm.replace('_','\\_').replace('=','$=$')
    zs=f'{z:.2f}'.replace('-','$-$'); zs=('\\textbf{'+zs+'}') if abs(z)>1.96 else zs
    rows.append(f'\\texttt{{{nm2}}} & {g:.3f} & {b:.3f} & {R["nu"]*b:.3f} & {dl:.3f} & {zs} \\\\'.replace('-0.','$-$0.').replace('& -','& $-$'))
T_wald='\n'.join(rows)
nsig=int((np.abs(W['z'])>1.96).sum()); nsig_bonf=int((np.abs(W['z'])>2.94).sum())
# ---------------- weights table (profile CIs) + diag
P=R['prof']
def ci(nm,mle):
    g,v=P[nm]; llmax=F['Z1IPG']['ll']; ok=g[2*(llmax-v)<=3.841]; return ok.min(),ok.max()
c0=ci('w0',0); c1=ci('w1',0)
th1=F['Z1IPG']['th']; th2=F['Z2IPG']['th']; th0=F['ZIPG0']['th']
rows=[f'$k=0$ & {th0[20]:.3f} & -- & -- & -- & -- \\\\',
      f'$k=1$ & {th1[20]:.3f} & {th1[21]:.4f} & -- & [{c0[0]:.3f}, {c0[1]:.3f}] & [{c1[0]:.4f}, {c1[1]:.4f}] \\\\',
      f'$k=2$ & {th2[20]:.3f} & {th2[21]:.4f} & {th2[22]:.4f} & -- & -- \\\\']
T_w='\n'.join(rows)
D=R['diag']
rows=[]
for lab,k in (('Poisson','Poisson'),('NB2','NB2'),('ZIPG ($k=0$)','ZIPG0'),('$\\ZkIPG$ ($k=1$)','Z1IPG')):
    r=D[k]; w=r['w']; ws='--' if w is None else ', '.join(f'{x:.3f}' for x in w)
    rows.append(f'{lab} & {r["df"]} & {r["ll"]:,.1f} & {r["aic"]:,.1f} & {r["bic"]:,.1f} & {r["llte"]:,.1f} & {r["loge"]:.3f} & {ws} \\\\'.replace(',','\\,').replace('\\,\\','\\,\\').replace('\\, ',', '))
T_diag='\n'.join(rows).replace('-1','$-$1')
# ---------------- pairs
Pr=E['pairs']
lab={'Hyb1':'Hybrid $k=1$','CPGXGB':'XGBoost Poisson--Gamma (no inflation)','PoissonXGB':'Poisson-XGBoost','MultiXGB':'Multinomial-XGBoost','Hyb0':'Hybrid $k=0$','Hyb2':'Hybrid $k=2$','Z1IPG':'$\\ZkIPG$ ($k=1$) GLM','Tweedie GLM':'Tweedie GLM','NB2':'NB2--Gamma GLM','CPG':'Uninflated CPG GLM'}
order=[('Hyb1','CPGXGB'),('Hyb1','PoissonXGB'),('Hyb1','MultiXGB'),('Hyb1','Hyb0'),('Hyb2','Hyb1'),('Hyb1','Z1IPG'),('Z1IPG','Tweedie GLM'),('Z1IPG','NB2'),('Z1IPG','CPG'),('CPGXGB','Tweedie GLM')]
rows=[]
for a,b in order:
    dl,lo,hi=Pr[(a,b)]; sig='$^{*}$' if (lo>0 or hi<0) else ''
    rows.append(f'{lab[a]} $-$ {lab[b]} & {100*dl:+.2f} & [{100*lo:+.2f}, {100*hi:+.2f}]{sig} \\\\'.replace('+','$+$').replace('-0','$-$0').replace(' -','$-$'))
EX=E['ex']
for nm in EX:
    gb=EX[nm]['gb']; dl=EX[nm]['M']['gini']-M['Tweedie GLM']['gini']; dd=gb-E['gb']['Tweedie GLM']; lo,hi=np.quantile(dd,[.025,.975])
    rows.append(f'{nm} $-$ Tweedie GLM & {100*dl:+.2f} & [{100*lo:+.2f}, {100*hi:+.2f}]$^{{*}}$ \\\\'.replace('+','$+$'))
T_pairs='\n'.join(rows).replace('$-$ $-$','$-$')
# ---------------- shapley
res=SH['res']; vn=['\\texttt{veh\\_value}','\\texttt{veh\\_body}','\\texttt{veh\\_age}','\\texttt{gender}','\\texttt{area}','\\texttt{agecat}']
rows=[f'{v} & {m:.2f} \\\\' for v,m in zip(vn,res['mean_abs'])]
T_shap='\n'.join(rows)
K={}
K.update(T_main=T_main,T_wald=T_wald,T_w=T_w,T_diag=T_diag,T_pairs=T_pairs,T_shap=T_shap)
# scalars
tw=R['tweedie']
seq=R['seq']
K.update(nu=f'{R["nu"]:.3f}',nu_se=f'{W["nu_se"]:.3f}',p_tw=f'{tw["p"]:.2f}',nu_tw=f'{tw["nu"]:.2f}',LRB=f'{tw["LRB"]:.1f}',pLRB=sci(tw['LRB'] and chi2.sf(tw['LRB'],19)),Wstat=f'{W["W"]:.1f}',pW=sci(W['pval']),
 nsig=str(nsig),nsig_b=str(nsig_bonf),
 LR0=f'{seq[0][2]:.1f}',p0=sci(seq[0][3]),LR1=f'{seq[1][2]:.1f}',p1=sci(seq[1][3]),LR2=f'{seq[2][2]:.1f}',p2=f'{seq[2][3]:.3f}',
 w0=f'{th1[20]:.3f}',w1=f'{th1[21]:.4f}',c0lo=f'{c0[0]:.3f}',c0hi=f'{c0[1]:.3f}',c1lo=f'{c1[0]:.4f}',c1hi=f'{c1[1]:.4f}',
 w2=f'{th2[22]:.4f}',
 aicZ1=f'{F["Z1IPG"]["aic"]:,.1f}'.replace(',','\\,'),aicNB=f'{F["NB2"]["aic"]:,.1f}'.replace(',','\\,'),bicZ1=f'{F["Z1IPG"]["bic"]:,.1f}'.replace(',','\\,'),bicNB=f'{F["NB2"]["bic"]:,.1f}'.replace(',','\\,'),
 daic=f'{F["NB2"]["aic"]-F["Z1IPG"]["aic"]:.1f}',dbic=f'{F["NB2"]["bic"]-F["Z1IPG"]["bic"]:.1f}',
 lt_hy1=num(OUT['Hyb1']['ll_te']),lt_Z1=num(F['Z1IPG']['llte']),lt_NB=num(F['NB2']['llte']),
 logE=f'{D["Poisson"]["loge"]:.2f}',dll_e=f'{D["Poisson"]["ll"]-F["CPG"]["ll"]:.1f}',
 LRe=f'{2*(D["Z1IPG"]["ll"]-D["Poisson"]["ll"]):.1f}',we0=f'{D["Z1IPG"]["w"][0]:.3f}',we1=f'{D["Z1IPG"]["w"][1]:.4f}',logE_Z1=f'{D["Z1IPG"]["loge"]:.2f}',
 daic_e=f'{D["NB2"]["aic"]-D["Z1IPG"]["aic"]:.1f}',dbic_e=f'{D["NB2"]["bic"]-D["Z1IPG"]["bic"]:.1f}',
 g_tw=f'{100*M["Tweedie GLM"]["gini"]:.1f}',g_z1=f'{100*M["Z1IPG"]["gini"]:.1f}',g_nb=f'{100*M["NB2"]["gini"]:.1f}',g_cpg=f'{100*M["CPG"]["gini"]:.1f}',
 g_txg=f'{100*M["CPGXGB"]["gini"]:.1f}',p_hc=f'{100*Pr[("Hyb1","CPGXGB")][0]:+.1f}',p_hp=f'{100*Pr[("Hyb1","PoissonXGB")][0]:+.1f}',p_hm=f'{100*Pr[("Hyb1","MultiXGB")][0]:+.1f}',ci_hc=f'[{100*Pr[("Hyb1","CPGXGB")][1]:+.1f},{100*Pr[("Hyb1","CPGXGB")][2]:+.1f}]',nsw=str(int((np.diff(np.sign((E['curves']['CPGXGB']-E['curves']['Hyb1'])[1:-1]))!=0).sum())),g_pxg=f'{100*M["PoissonXGB"]["gini"]:.1f}',g_mxg=f'{100*M["MultiXGB"]["gini"]:.1f}',g_h0=f'{100*M["Hyb0"]["gini"]:.1f}',g_h1=f'{100*M["Hyb1"]["gini"]:.1f}',g_h2=f'{100*M["Hyb2"]["gini"]:.1f}',
 g_pe=f'{100*EX["Poisson (free log e)"]["M"]["gini"]:.1f}',
 gse=f'{100*np.mean([M[k]["gini_se"] for k in M]):.1f}',
 rmse_lo=f'{min(M[k]["rmse"] for k in M):.1f}',rmse_hi=f'{max(M[k]["rmse"] for k in M):.1f}',sdS=f'{S[te].std():.1f}',
 dev_lo=f'{min(M[k]["dev"] for k in M):.1f}',dev_hi=f'{max(M[k]["dev"] for k in M):.1f}',
 d_hz=f'{100*Pr[("Hyb1","Z1IPG")][0]:.2f}',
 h1_wm=f'{OUT["Hyb1"]["wmean"][0]:.3f}',h1_ws=f'{OUT["Hyb1"]["wsd"][0]:.3f}',h1_w1m=f'{OUT["Hyb1"]["wmean"][1]:.4f}',h1_w1s=f'{OUT["Hyb1"]["wsd"][1]:.5f}',
 h1_rounds=str(OUT['Hyb1']['rounds']),h1_depth=str(OUT['Hyb1']['depth']),h0_rounds=str(OUT['Hyb0']['rounds']),h2_rounds=str(OUT['Hyb2']['rounds']),
 tx_cfg=f'depth {OUT["CPGXGB"]["depth"]}, learning rate {OUT["CPGXGB"]["lr"]}, {OUT["CPGXGB"]["rounds"]} trees for the counts, depth {OUT["CPGXGB"]["sev"]["depth"]}, learning rate {OUT["CPGXGB"]["sev"]["lr"]}, {OUT["CPGXGB"]["sev"]["rounds"]} trees for the severity',px_cfg=f'depth {OUT["PoissonXGB"]["depth"]}, {OUT["PoissonXGB"]["rounds"]} trees',mx_cfg=f'depth {OUT["MultiXGB"]["depth"]}, {OUT["MultiXGB"]["rounds"]} trees',
 n2=f'{OUT["MultiXGB"]["n2"]:.2f}',
 tp_gini=f'{100*TP["gini"]:.1f}',tp_conv='did not converge' if not TP['conv'] else 'converged',tp_n=str(TP['n']),
 vtop=f'{res["top_vv_total"][0]:.2f}',vtop_lo=f'{res["top_vv_total"][1]:.2f}',vtop_hi=f'{res["top_vv_total"][2]:.2f}',vtop_g1=f'{res["top_vv_g1"][0]:.2f}',vtop_g1lo=f'{res["top_vv_g1"][1]:.2f}',vtop_g1hi=f'{res["top_vv_g1"][2]:.2f}',
 a1=f'{res["a1_total"][0]:.2f}',a1lo=f'{res["a1_total"][1]:.2f}',a1hi=f'{res["a1_total"][2]:.2f}',a1_g1=f'{res["a1_g1"][0]:.2f}',a1_sh=f'{100*res["a1_g1"][0]/res["a1_total"][0]:.0f}',v_sh=f'{100*res["share_g1_vv"]:.0f}',
 ntop=str(res['n_top']),na1=str(res['n_a1']),gbar=f'{res["gbar"]:.2f}',gexp=f'{res["mean_g_expl"]:.2f}',
 u50_t=f'{100*E["curves"]["CPGXGB"][50]:.1f}',u50_h=f'{100*E["curves"]["Hyb1"][50]:.1f}',
 ntr=f'{ntr:,}'.replace(',','\\,'),nte=f'{len(te):,}'.replace(',','\\,'))
tpl=open('sec7_template.tex').read()
for k,v in K.items(): tpl=tpl.replace('@@'+k+'@@',str(v))
left=re.findall('@@[A-Za-z0-9_]+@@',tpl); assert not left,left
open('sec7_new.tex','w').write(tpl); print('ok')
