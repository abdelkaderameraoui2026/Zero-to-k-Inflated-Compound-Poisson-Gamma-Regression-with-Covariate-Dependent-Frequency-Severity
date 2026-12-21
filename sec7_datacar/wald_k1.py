"""Wald test of proportional slopes (Corollary 1) for the k=1 model with estimated, interior weights (offset log e), training sample."""
from sev_exposure import *
tr, te = split(len(d)); f = Freq('z', X[tr], N[tr], e[tr], 1); th, ll = f.fit(np.r_[poisson_irls(X[tr], Nf[tr], loge[tr]), .3, .01])
H = -f.hess(th); Vm = np.linalg.inv(H); sc = f.score(th); Vr = Vm @ (sc.T @ sc) @ Vm
_, b, nu, Vm0, Vr0, _ = stacked(X, loge, tr); p = 20
A = X[tr]; n = Nf[tr]; s = S[tr]; mu = np.exp(A @ b)
print('ll', ll, 'w', th[20:], 'max|score|', abs(sc.sum(0)).max())
# severity influence functions (joint sandwich with the frequency scores)
q = n > 0; sb = (nu * (s / mu - n))[:, None] * A; sn = np.zeros(len(n)); sn[q] = n[q] * (np.log(nu * s[q] / mu[q]) + 1 - digamma(n[q] * nu)) - s[q] / mu[q]
Hs = np.zeros((21, 21)); Hs[:20, :20] = nu * A.T @ (A * (s / mu)[:, None]); Hs[20, 20] = (n[q] ** 2 * polygamma(1, n[q] * nu) - n[q] / nu).sum()
c_ = -((s / mu - n)[:, None] * A).sum(0); Hs[20, :20] = c_; Hs[:20, 20] = c_
IF = np.column_stack([(sc @ Vm)[:, :20], np.column_stack([sb, sn]) @ np.linalg.inv(Hs)])
VR = IF.T @ IF; VM = Vm0.copy(); VM[:20, :20] = Vm[:20, :20]
for nm, V in (('model', VM), ('robust', VR)):
    r = wald(th[:20], b, nu, V, list(range(1, 20))); print(nm, r['W'], r['df'], r['p'])
