"""Regularised truncated-Poisson estimator of gamma (reviewer T9).
Penalised conditional likelihood of N given N>k (k=1), ridge on the slopes towards the uninflated
Poisson GLM slopes; the penalty kappa is chosen on a validation split of the training data by the
Z1IPG count log-likelihood with the weights re-estimated given gamma."""
import numpy as np, pickle, warnings
from scipy.optimize import minimize
warnings.filterwarnings('ignore')
from lib import *

R = pickle.load(open('step2.pkl', 'rb'))
d = load(); X, names = design(d); N = d.numclaims.values; S = d.claimcst0.values; e = d.exposure.values
tr, te = R['tr'], R['te']; b = R['beta']; muhat = np.exp(X @ b)
rng = np.random.default_rng(3); p_ = rng.permutation(len(tr)); a, v = tr[p_[:int(.8 * len(tr))]], tr[p_[int(.8 * len(tr)):]]
P = X.shape[1]


def tp_fit(idx, kappa, gref):
    m = N[idx] > 1; Xa, ya, ea = X[idx][m], N[idx][m].astype(float), e[idx][m]
    def f(g):
        lam = ea * np.exp(Xa @ g); T = -np.expm1(-lam) - lam * np.exp(-lam)
        val = -(pois_logpmf(ya, lam) - np.log(T)).sum() + 0.5 * kappa * np.sum((g[1:] - gref[1:]) ** 2)
        # gradient: d/dg [log p - log T] = (y - lam - lam*dT/dlam / T) x, dT/dlam = lam e^{-lam}
        r = ya - lam - lam * (lam * np.exp(-lam)) / T
        gr = -(r[:, None] * Xa).sum(0); gr[1:] += kappa * (g[1:] - gref[1:])
        return val, gr
    r = minimize(f, gref.copy(), jac=True, method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10))
    return r.x, r.success


def weights_given_gamma(idx, g):
    fz = Freq('z', X[idx], N[idx], e[idx], 1)
    th, ll = fz.fit(np.r_[g, 0.4, 0.01], free={i: g[i] for i in range(P)})
    return th


res = {}
gref_a = poisson_irls(X[a], N[a].astype(float), np.log(e[a]))
for kappa in (0.0, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4):
    g, ok = tp_fit(a, kappa, gref_a)
    th = weights_given_gamma(a, g)
    llv = Freq('z', X[v], N[v], e[v], 1).loglik(th)
    res[kappa] = (llv, ok)
    print('kappa', kappa, 'conv', ok, 'val ll', round(llv, 2), 'w', np.round(th[P:], 4), flush=True)
kbest = max(res, key=lambda k: res[k][0])
gref = poisson_irls(X[tr], N[tr].astype(float), np.log(e[tr]))
g, ok = tp_fit(tr, kbest, gref); th = weights_given_gamma(tr, g)
ft = Freq('z', X[te], N[te], e[te], 1); llte = ft.loglik(th)
gte = ft.mean(th, X[te], e[te]) * muhat[te]
M = metrics(S[te], gte, e[te])
print('best kappa', kbest, 'conv', ok, 'test ll', llte, M)
pickle.dump(dict(res=res, kbest=kbest, g=g, th=th, llte=llte, M=M, conv=ok), open('tp_ridge.pkl', 'wb'))
