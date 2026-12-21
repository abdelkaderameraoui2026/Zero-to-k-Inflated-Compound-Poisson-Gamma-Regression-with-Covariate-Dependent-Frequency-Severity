"""Remark rem:gap: information per policy for log(lambda) with known weights versus unrestricted weights
(q T_k V_k), k=1, w=(0.08,0.02), unit exposure."""
import numpy as np
from scipy.stats import poisson

def info_known(lam, w):
    k = len(w) - 1; q = 1 - sum(w); n = np.arange(40); p = poisson.pmf(n, lam)
    pi = q * p; pi[:k + 1] += w; dlam = q * (np.r_[0, p[:-1]] - p)
    return lam ** 2 * np.sum(dlam ** 2 / pi)

def info_eff(lam, w):
    k = len(w) - 1; q = 1 - sum(w); T = poisson.sf(k, lam); n = np.arange(40); p = poisson.pmf(n, lam)
    m = n > k; pm = p[m] / T; mu = (n[m] * pm).sum(); V = ((n[m] - mu) ** 2 * pm).sum()
    return q * T * V

for lam in (0.07, 0.2):
    a, b = info_known(lam, [0.08, 0.02]), info_eff(lam, [0.08, 0.02])
    print(f'lambda={lam}: known w {a:.4f}, unrestricted w {b:.2e}, ratio {a/b:.0f}, SE factor {np.sqrt(a/b):.1f}')
