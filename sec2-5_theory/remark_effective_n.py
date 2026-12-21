"""Remark rem:effn and Proposition prop:info: closed form of the Scheme A efficient information for lambda,
checked against a finite-difference evaluation, and the small-lambda approximation q lambda^k/(k+2)!."""
import numpy as np
from math import factorial
from scipy.stats import poisson

def pi_vec(lam, w, N=80):
    k = len(w) - 1; q = 1 - sum(w); p = poisson.pmf(np.arange(N), lam); pi = q * p; pi[:k + 1] += w; return pi

def eff_fd(lam, w, h=1e-6):
    th = np.array([lam] + list(w)); f = lambda t: pi_vec(t[0], t[1:]); pi = f(th)
    J = np.array([(f(th + h * np.eye(len(th))[i]) - f(th - h * np.eye(len(th))[i])) / (2 * h) for i in range(len(th))])
    I = (J / pi) @ J.T; a = I[0, 0]; b = I[0, 1:]; C = I[1:, 1:]
    return a - b @ np.linalg.solve(C, b)

def eff_closed(lam, w):
    k = len(w) - 1; q = 1 - sum(w); T = poisson.sf(k, lam); n = np.arange(200); p = poisson.pmf(n, lam)
    m = n > k; pm = p[m] / T; mu = (n[m] * pm).sum(); V = ((n[m] - mu) ** 2 * pm).sum()
    return q * T * V / lam ** 2

for lam, w in ((0.07, [0.08, 0.02]), (0.2, [0.08, 0.02]), (0.5, [0.1, 0.1])):
    k = len(w) - 1; q = 1 - sum(w)
    fd, cl = eff_fd(lam, w), eff_closed(lam, w); small = q * lam ** k / factorial(k + 2)
    print(f'lambda={lam}, w={w}: finite difference {fd:.6e}, closed form {cl:.6e}, rel. diff {abs(fd/cl-1):.1e}; '
          f'small-lambda approx {small:.6e} ({100*(small/cl-1):+.1f}%)')
m, q, lam = 47500, 0.9, 0.07
print(f'relative variance bound 6/(m q lambda^3) = {6/(m*q*lam**3):.3f}, relative SE = {np.sqrt(6/(m*q*lam**3)):.2f}')
