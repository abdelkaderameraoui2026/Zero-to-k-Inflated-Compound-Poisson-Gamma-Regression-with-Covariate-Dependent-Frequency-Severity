"""Table 2 (tab:weights) and Proposition 7: mixing weights of the k=1 boundary LR test (homogeneous model,
Scheme A) from the closed form (eq:Itilde)-(eq:weights_k1), the exact 5% critical value, the size of the
binomial-weight test, and the Monte Carlo check quoted in the caption (2e4 draws at lambda=0.07, seed 2026)."""
import numpy as np, sys, os
from scipy.stats import chi2
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'sec6_simulation'))
from core import chibar_weights_and_crit

def weights(lam):
    I00 = np.expm1(lam) - lam; I01 = -lam; I11 = (np.exp(lam) - lam - (1 - lam) ** 2) / lam
    rho = I01 / np.sqrt(I00 * I11)
    w0 = 0.25 + np.arcsin(rho) / (2 * np.pi); w2 = 0.25 - np.arcsin(rho) / (2 * np.pi)
    return rho, w0, w2, np.array([[I00, I01], [I01, I11]])

cbin = brentq(lambda c: 0.5 * chi2.sf(c, 1) + 0.25 * chi2.sf(c, 2) - 0.05, 1, 10)
print(f'binomial-weight critical value: {cbin:.4f}')
print(r'$\lambda$ & $\rho$ & $\varpi_0$ & $\varpi_2$ & $c_{0.05}$ & size at $4.23$ \\')
for lam in (0.01, 0.03, 0.07, 0.15, 0.30, 1.00):
    rho, w0, w2, _ = weights(lam)
    c = brentq(lambda c: 0.5 * chi2.sf(c, 1) + w2 * chi2.sf(c, 2) - 0.05, 1, 10)
    size = 0.5 * chi2.sf(cbin, 1) + w2 * chi2.sf(cbin, 2)
    print(f'${lam:.2f}$ & ${rho:.4f}$ & ${w0:.4f}$ & ${w2:.4f}$ & ${c:.3f}$ & ${100*size:.2f}\\%$ \\\\'.replace('$-', '$-'))
# expansion rho = -1 + lambda/24 + O(lambda^2)
for lam in (0.01, 0.03):
    rho = weights(lam)[0]; print(f'lambda={lam}: (rho+1)/lambda = {(rho+1)/lam:.5f}  (1/24 = {1/24:.5f})')
# Monte Carlo projection quoted in the caption
_, _, _, It = weights(0.07)
wts, crit, _ = chibar_weights_and_crit(It, 0.05, 20000, np.random.default_rng(2026))
Zs = None
size_mc = sum(w * chi2.sf(cbin, r) for r, w in enumerate(wts) if r > 0)
print(f'Monte Carlo (2e4 draws, lambda=0.07): weights {np.round(wts,4)}, c_0.05 = {crit:.3f}, size at 4.23 = {100*size_mc:.2f}%')
