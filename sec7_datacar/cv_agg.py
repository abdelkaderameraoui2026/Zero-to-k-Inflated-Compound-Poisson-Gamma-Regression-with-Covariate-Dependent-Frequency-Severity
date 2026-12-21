import pickle, glob, numpy as np
from scipy.stats import t as tdist
F = sorted(glob.glob('cv/cv_*.pkl')); Rs = [pickle.load(open(f, 'rb')) for f in F]
Rs = [r for r in Rs if r['seed'] != 20261220]
J = len(Rs); ntr, nte = Rs[0]['ntr'], Rs[0]['nte']
models = list(Rs[0]['M'].keys())
A = {m: {k: np.array([r['M'][m][k] for r in Rs]) for k in Rs[0]['M'][m]} for m in models}
def ci(d):
    mb = d.mean(); s2 = d.var(ddof=1); se = np.sqrt((1 / J + nte / ntr) * s2); q = tdist.ppf(.975, J - 1)
    return mb, mb - q * se, mb + q * se, int((d > 0).sum())
print('J', J, 'npos_te mean', np.mean([r['npos_te'] for r in Rs]))
for m in models:
    g = 100 * A[m]['gini']; ll = A[m].get('ll')
    print(f"{m:12s} Gini {g.mean():5.1f} sd {g.std(ddof=1):4.1f} min {g.min():5.1f} max {g.max():5.1f} | dev {A[m]['dev'].mean():6.2f} | rmse {A[m]['rmse'].mean():7.2f}" + (f" | ll {ll.mean():9.1f}" if ll is not None else ''))
pairs = [('Z1IPG', 'TwGLM'), ('Z1IPG', 'TwGLM-e'), ('TwGLM-e', 'TwGLM'), ('Pois-e', 'CPG'), ('Z1IPG-e', 'Pois-e'), ('Z1IPG-w(e)', 'Pois-e'), ('Z1IPG', 'NB2'),
         ('Hyb1', 'TweedieXGB'), ('Hyb1', 'XGB-CPG'), ('Hyb1', 'PoissonXGB'), ('Hyb1', 'Hyb0'), ('Hyb2', 'Hyb1'), ('Hyb1', 'Z1IPG'),
         ('XGB-Z1IPG', 'XGB-CPG'), ('XGB-Z0IPG', 'XGB-CPG'), ('XGB-Z1IPG', 'TweedieXGB'), ('TweedieXGB', 'TwGLM-e'), ('Hyb1', 'TwGLM-e'), ('XGB-Z0IPG', 'Hyb0')]
P = {}
for a, b in pairs:
    d = 100 * (A[a]['gini'] - A[b]['gini']); r = ci(d); P[(a, b, 'gini')] = r
    line = f"Gini {a:11s}-{b:11s} {r[0]:+6.2f} [{r[1]:+6.2f},{r[2]:+6.2f}] wins {r[3]}/{J}"
    if 'll' in A[a] and 'll' in A[b]:
        dl = A[a]['ll'] - A[b]['ll']; rl = ci(dl); P[(a, b, 'll')] = rl
        line += f" | ll {rl[0]:+7.2f} [{rl[1]:+7.2f},{rl[2]:+7.2f}] wins {rl[3]}/{J}"
    dd = A[a]['dev'] - A[b]['dev']; rd = ci(dd); P[(a, b, 'dev')] = rd
    line += f" | dev {rd[0]:+6.3f} [{rd[1]:+6.3f},{rd[2]:+6.3f}]"
    print(line)
pickle.dump(dict(A=A, P=P, J=J, ntr=ntr, nte=nte), open('cv_agg.pkl', 'wb'))
