"""LaTeX for the tables and in-text numbers added in the revision, from the cached results.

  Table 11  (tab:lowfreq_schemeA)  <- ../sec6_simulation/lowfreq_schemeA/res_*.jsonl
  Table 12  (tab:semisyn)          <- semisyn_agg.pkl
  Table 13  (tab:datacar), rows 'Tweedie GLM free log e', 'Tweedie XGBoost', 'Z1IPG w(log e)' <- newrows.pkl
  Table 16  (tab:expodiag), row 'Z1IPG w(log e)'                                         <- newrows.pkl
  Table 17  (tab:cv)               <- cv_agg.pkl
  Table 18  (tab:cvpairs)          <- cv_agg.pkl
  Section 7, paragraph 5 (regularised truncated-Poisson estimator) <- tp.pkl, tp_ridge.pkl

Usage:  python3 tables_revision.py            (writes ../outputs/tables_revision.tex and prints it)
"""
import json, os, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs', 'tables_revision.tex')
L = []


def p(s=''):
    L.append(s)


def neg(x, fmt):
    """MDPI-style minus sign for negative numbers in text mode."""
    s = format(x, fmt)
    return '$-$' + s[1:] if s.startswith('-') else s


def thou(x, nd=1):
    s = f'{abs(x):,.{nd}f}'.replace(',', '\\,')
    return ('$-$' if x < 0 else '') + s


# ----------------------------------------------------------------- Table 11
p('% ---------------- Table 11 (tab:lowfreq_schemeA)')
LF = os.path.join(HERE, '..', 'sec6_simulation', 'lowfreq_schemeA')
lab = {0: 'S6N ($H_0$: $\\mathbf w=\\mathbf 0$)', 1: 'S6 ($\\mathbf w=(0.08,0.02)$)', 2: 'S8 (NB2, $r=4$)'}
for m in (10000, 47500):
    p(f'\\multirow{{3}}{{*}}{{${m // 1000}\\,{m % 1000:03d}$}}')
    for sc in (0, 1, 2):
        D = [json.loads(l) for l in open(os.path.join(LF, f'res_{sc}_{m}.jsonl'))]
        LR = np.array([d['LR'] for d in D]); c = np.array([d['c'] for d in D]); W = np.array([d['w'] for d in D])
        rej = (LR > c).mean() * 100; z0 = (W[:, 0] < 1e-6).mean() * 100; z1 = (W[:, 1] < 1e-6).mean() * 100
        inter = ((W[:, 0] > 1e-6) & (W[:, 1] > 1e-6)).mean() * 100
        p(f' & {lab[sc]} & {rej:.1f} & {c.mean():.3f} & {W[:, 0].mean():.3f} & {W[:, 1].mean():.3f} & '
          f'{z0:.1f}\\% & {z1:.1f}\\% & {inter:.1f}\\% \\\\   % R={len(D)}')
    p('\\midrule')

# ----------------------------------------------------------------- Table 12
p(); p('% ---------------- Table 12 (tab:semisyn)')
SS = pickle.load(open(os.path.join(HERE, 'semisyn_agg.pkl'), 'rb')); rows = SS['rows']
show = [('w0', '$w_0$'), ('w1', '$w_1$'), ('gamma:intercept', '$\\gamma_0$ (intercept)'),
        ('gamma:agecat=6', '$\\gamma$ (\\texttt{agecat}$=6$)'), ('gamma:gender=M', '$\\gamma$ (\\texttt{gender}$=$M)'),
        ('gamma:veh_value', '$\\gamma$ (\\texttt{veh\\_value})')]
for key, name in show:
    true, bias, rmse, sd, mse, cp = rows[key]
    p(f'{name} & {neg(true, ".4f")} & {neg(bias, ".4f")} & {sd:.4f} & {mse:.4f} & {cp:.1f} \\\\')
p(f'${len(SS["cps"]) - 1}$ slopes (average) & -- & -- & -- & -- & {SS["cps"][1:].mean():.1f} \\\\'
  f'   % range {SS["cps"][1:].min():.1f}-{SS["cps"][1:].max():.1f}')
true, bias, rmse, sd, mse, cp = rows['nu']
p(f'$\\nu$ & {true:.4f} & {neg(bias, ".4f")} & {sd:.4f} & -- & -- \\\\   % R={SS["R"]}')

# ----------------------------------------------------------------- Tables 13 and 16, new rows
p(); p('% ---------------- Table 13 (tab:datacar), new rows')
NR = pickle.load(open(os.path.join(HERE, 'newrows.pkl'), 'rb'))
for k, name in (('TwGLM-e', 'Tweedie GLM, free coefficient on $\\log e$'), ('TweedieXGB', 'Tweedie XGBoost (\\texttt{reg:tweedie})')):
    M = NR[k]['M']
    p(f'{name} & --- & --- & --- & --- & --- & {M["rmse"]:.2f} & {M["dev"]:.2f} & {100 * M["gini"]:.1f} ({100 * M["gini_se"]:.1f}) \\\\')
z = NR['Z1IPG-w(e)']; M = z['M']
p(f'$\\ZkIPG$ ($k=1$, weights logit-linear in $\\log e$) & {z["df"]} & {thou(z["ll"])} & {z["aic"]:.1f} & {z["bic"]:.1f} & '
  f'{thou(z["llte"])} & {M["rmse"]:.2f} & {M["dev"]:.2f} & {100 * M["gini"]:.1f} ({100 * M["gini_se"]:.1f}) \\\\')
F2 = pickle.load(open(os.path.join(HERE, 'step2.pkl'), 'rb'))['fits']
p('% NB2 and GP rows of Table 13 with two decimals (the two models differ only in the second decimal); other columns as in build7.py')
for k in ('NB2', 'GP'):
    f_ = F2[k]
    p(f'% {k}: df={f_["df"]}, ll_train={f_["ll"]:.2f}, AIC={f_["aic"]:.2f}, BIC={f_["bic"]:.2f}, ll_test={f_["llte"]:.2f}')
p('% ---------------- Table 16 (tab:expodiag), last row (weights: median over the hold-out policies)')
wq = z['wq']
p(f'$\\ZkIPG$ ($k=1$), $\\mathbf w(\\log e)$ & {z["df"]} & {thou(z["ll"])} & {thou(z["aic"])} & {thou(z["bic"])} & '
  f'{thou(z["llte"])} & 1 (offset) & {wq[1, 0]:.3f}, {wq[1, 1]:.3f}$^{{a}}$ \\\\')
p(f'% (a) 10%-90% range of w0: {wq[0, 0]:.3f}-{wq[2, 0]:.3f}; of w1: {wq[0, 1]:.4f}-{wq[2, 1]:.4f}; '
  f'slopes b_c on log e and intercepts a_c: {np.round(z["th"], 4).tolist()}')
p(f'% Tweedie GLM free coefficient on log e: {NR["TwGLM-e"]["coef"]:.4f}')

# ----------------------------------------------------------------- Table 17
p(); p('% ---------------- Table 17 (tab:cv)')
CV = pickle.load(open(os.path.join(HERE, 'cv_agg.pkl'), 'rb')); A, P, J = CV['A'], CV['P'], CV['J']
T17 = [('TwGLM', 'Tweedie GLM, offset $\\log e$'), ('TwGLM-e', 'Tweedie GLM, free coefficient on $\\log e$'),
       ('TweedieXGB', 'Tweedie XGBoost'), None,
       ('CPG', 'Uninflated CPG, offset'), ('NB2', 'NB2, offset'), ('Pois-e', 'Poisson, free coefficient on $\\log e$'),
       ('Z1IPG', '$\\ZkIPG$ $k=1$, offset'), ('Z1IPG-e', '$\\ZkIPG$ $k=1$, free coefficient on $\\log e$'),
       ('Z1IPG-w(e)', '$\\ZkIPG$ $k=1$, weights depending on $\\log e$'), None,
       ('PoissonXGB', 'Poisson-XGBoost'), ('XGB-CPG', 'XGB-CPG (boosted $\\lambda$, $\\mathbf w=\\mathbf 0$)'),
       ('XGB-Z0IPG', 'XGB-$Z_0$IPG (boosted $\\lambda$, constant $w_0$)'),
       ('XGB-Z1IPG', 'XGB-$Z_1$IPG (boosted $\\lambda$, constant $w_0,w_1$)'),
       ('Hyb0', 'Hybrid $k=0$ (GLM $\\lambda$, boosted $w_0$)'), ('Hyb1', 'Hybrid $k=1$ (GLM $\\lambda$, boosted $w_0,w_1$)'),
       ('Hyb2', 'Hybrid $k=2$')]
for r in T17:
    if r is None:
        p('\\midrule'); continue
    k, name = r; g = 100 * A[k]['gini']
    ll = f'{thou(A[k]["ll"].mean())}' if 'll' in A[k] else '--'
    p(f'{name} & {g.mean():.1f} ({g.std(ddof=1):.1f}) & {np.median(A[k]["dev"]):.2f} & {ll} \\\\')
p(f'% J={J} splits, n_train={CV["ntr"]}, n_test={CV["nte"]}')

# ----------------------------------------------------------------- Table 18
p(); p('% ---------------- Table 18 (tab:cvpairs)  (* : interval excludes 0)')
ab = {'Z1IPG': 'Z1-off', 'TwGLM': 'Tw-off', 'NB2': 'NB2', 'TwGLM-e': 'Tw-free', 'Z1IPG-e': 'Z1-free', 'Pois-e': 'Poi-free',
      'Z1IPG-w(e)': 'Z1-w$(e)$', 'Hyb1': 'Hyb1', 'TweedieXGB': 'Tw-XGB', 'XGB-CPG': 'XGB-CPG', 'PoissonXGB': 'P-XGB',
      'Hyb0': 'Hyb0', 'Hyb2': 'Hyb2', 'XGB-Z0IPG': 'XGB-$Z_0$IPG', 'XGB-Z1IPG': 'XGB-$Z_1$IPG'}
T18 = [('Z1IPG', 'TwGLM'), ('Z1IPG', 'NB2'), ('TwGLM-e', 'TwGLM'), ('Z1IPG', 'TwGLM-e'), ('Z1IPG-e', 'Pois-e'),
       ('Z1IPG-w(e)', 'Pois-e'), ('Hyb1', 'TwGLM-e'), ('Hyb1', 'TweedieXGB'), ('Hyb1', 'XGB-CPG'), ('Hyb1', 'PoissonXGB'),
       ('Hyb1', 'Z1IPG'), ('Hyb1', 'Hyb0'), ('Hyb2', 'Hyb1'), ('XGB-Z0IPG', 'Hyb0'), ('XGB-Z0IPG', 'XGB-CPG'),
       ('XGB-Z1IPG', 'XGB-CPG'), ('XGB-Z1IPG', 'TweedieXGB'), ('TweedieXGB', 'TwGLM-e')]


def iv(r, nd):
    def f(x):  # an extra decimal when a bound would round to zero
        return f'{x:+.{nd + 1}f}' if 0 < abs(round(x, nd)) * 10 ** nd < 1 or (round(x, nd) == 0 and x != 0) else f'{x:+.{nd}f}'
    s = f'$[{f(r[1])},{f(r[2])}]'
    return s + ('^*$' if r[1] > 0 or r[2] < 0 else '$')


for a, b in T18:
    g = P[(a, b, 'gini')]
    line = f'{ab[a]} & {ab[b]} & ${g[0]:+.2f}$ & {iv(g, 2)} & {g[3]} & '
    if (a, b, 'll') in P:
        l_ = P[(a, b, 'll')]; line += f'${l_[0]:+.1f}$ & {iv(l_, 1)} \\\\'
    else:
        line += '-- & -- \\\\'
    p(line)

# ----------------------------------------------------------------- Section 7, paragraph 5
p(); p('% ---------------- Section 7, paragraph 5: truncated-Poisson estimator')
TP = pickle.load(open(os.path.join(HERE, 'tp.pkl'), 'rb')); TR = pickle.load(open(os.path.join(HERE, 'tp_ridge.pkl'), 'rb'))
p(f'% unpenalised: n(N>=2, train)={TP["n"]}, converged={TP["conv"]}, min eigenvalue of observed information={TP["minev"]:.1f}, '
  f'hold-out Gini={100 * TP["gini"]:.1f}%')
p('% validation count log-likelihood by kappa: ' + ', '.join(f'{k:g}: {v[0]:.2f}' for k, v in TR['res'].items()))
p(f'% selected kappa={TR["kbest"]:g}; hold-out count log-likelihood={TR["llte"]:.1f}; Gini={100 * TR["M"]["gini"]:.1f}%')

txt = '\n'.join(L) + '\n'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, 'w').write(txt)
print(txt)
