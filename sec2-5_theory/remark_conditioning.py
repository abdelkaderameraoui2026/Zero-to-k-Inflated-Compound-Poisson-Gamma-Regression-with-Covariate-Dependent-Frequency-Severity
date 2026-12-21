"""Remark rem:cond: smallest eigenvalue and condition number of the correlation matrix of the Scheme B scores
(homogeneous k=1 model, mu=2), by finite-difference scores and trapezoidal quadrature in y = log s."""
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson

def logf(th, ys, M=80):
    lam, w0, w1, nu, mu = th; q = 1 - w0 - w1; n = np.arange(1, M)
    lp = np.log(q) + poisson.logpmf(n, lam); lp[0] = np.log(q * np.exp(lp[0] - np.log(q)) + w1)
    r = nu / mu; s = np.exp(ys)[:, None]
    lg = (n * nu) * np.log(r) - gammaln(n * nu) + (n * nu - 1) * np.log(s) - r * s
    return logsumexp(lp[None, :] + lg, axis=1), np.log(w0 + q * np.exp(-lam))

def cond(lam, w, nu, mu=2.0, HH=1e-5):
    th = np.array([lam, w[0], w[1], nu, mu]); ys = np.linspace(-30, 10, 40001); dy = ys[1] - ys[0]
    lf, l0 = logf(th, ys); dens = np.exp(lf + ys); p0 = np.exp(l0); S = []; S0 = []
    for i in range(5):
        h = HH * max(1, abs(th[i])) if th[i] > 1e-3 else 1e-6; e = np.zeros(5); e[i] = h
        a, a0 = logf(th + e, ys); b, b0 = logf(th - e, ys); S.append((a - b) / (2 * h)); S0.append((a0 - b0) / (2 * h))
    S = np.array(S); S0 = np.array(S0)
    I = (S * dens * dy) @ S.T + np.outer(S0, S0) * p0
    d = np.sqrt(np.diag(I)); ev = np.linalg.eigvalsh(I / np.outer(d, d))
    return ev.min(), ev.max() / ev.min()

print('lambda  w            nu=2.5: rho_min  kappa      nu=1: rho_min  kappa')
for lam, w in ((1.0, (0.15, 0.10)), (0.2, (0.08, 0.02)), (0.07, (0.08, 0.02))):
    a = cond(lam, w, 2.5); b = cond(lam, w, 1.0)
    print(f'{lam:5.2f} {str(w):13s} {a[0]:.1e} {a[1]:.1e}    {b[0]:.1e} {b[1]:.1e}')
