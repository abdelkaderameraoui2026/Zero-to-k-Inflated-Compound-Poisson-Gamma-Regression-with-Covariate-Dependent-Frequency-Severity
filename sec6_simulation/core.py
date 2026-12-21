"""Scheme-B ZkIPG regression: likelihood, analytic score, MLE, tests.
theta = [gamma(p), beta(p), nu, w(k+1)];  log lambda = X gamma, log mu = X beta.
"""
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import minimize
from numpy.polynomial.laguerre import laggauss

NEG = -1e300


def lse(a):
    mx = a.max(axis=1, keepdims=True)
    return (mx + np.log(np.exp(a - mx).sum(axis=1, keepdims=True)))[:, 0], mx


class SchemeB:
    def __init__(self, X, S, k, M=60):
        self.X, self.S, self.k, self.M = X, S, k, M
        self.m, self.p = X.shape
        self.pos = S > 0
        self.Xp, self.Sp = X[self.pos], S[self.pos]
        self.X0 = X[~self.pos]
        self.logS = np.log(self.Sp)
        self.n = np.arange(1, M + 1)[None, :]
        self.lgn1 = gammaln(self.n + 1.0)
        self.d = 2 * self.p + 1 + (k + 1)

    def unpack(self, th):
        p = self.p
        return th[:p], th[p:2 * p], th[2 * p], th[2 * p + 1:]

    def _pos_terms(self, g, b, nu, w):
        n, M, k = self.n, self.M, self.k
        eta = w.sum()
        q = 1.0 - eta
        lam = np.exp(self.Xp @ g)
        mu = np.exp(self.Xp @ b)
        loglam = (self.Xp @ g)[:, None]
        lp = -lam[:, None] + n * loglam - self.lgn1          # log p_n, n=1..M
        wv = np.zeros((1, M))
        wv[0, :k] = w[1:]                                     # w_n for n=1..k
        with np.errstate(divide='ignore'):
            lq = np.log(max(q, 1e-300)) + lp
            lpi = np.where(wv > 0, np.logaddexp(lq, np.log(np.where(wv > 0, wv, 1.0))), lq)
        lg = (n * nu * (np.log(nu) - np.log(mu)[:, None]) - gammaln(n * nu)
              + (n * nu - 1.0) * self.logS[:, None] - nu * (self.Sp / mu)[:, None])
        a = lpi + lg
        lf, mx = lse(a)
        return lam, mu, lp, lpi, a, lf, mx, q, lg

    def loglik(self, th):
        g, b, nu, w = self.unpack(th)
        if w.sum() >= 0.9999 or nu <= 0:
            return -1e12
        q = 1 - w.sum()
        lam0 = np.exp(self.X0 @ g)
        pi0 = np.maximum(w[0] + q * np.exp(-lam0), 1e-300)
        ll = np.log(pi0).sum()
        lf = self._pos_terms(g, b, nu, w)[5]
        out = ll + lf.sum()
        return out if np.isfinite(out) else -1e12

    def scores(self, th):
        """per-observation score matrix (m x d), ordered as theta."""
        g, b, nu, w = self.unpack(th)
        k, p, M = self.k, self.p, self.M
        eta = w.sum()
        q = 1 - eta
        sc = np.zeros((self.m, self.d))
        # zeros
        z = ~self.pos
        lam0 = np.exp(self.X0 @ g)
        pi0 = np.maximum(w[0] + q * np.exp(-lam0), 1e-300)
        gl0 = -q * np.exp(-lam0) / pi0
        sc[np.ix_(z, np.arange(p))] = (gl0 * lam0)[:, None] * self.X0
        for j in range(k + 1):
            sc[z, 2 * p + 1 + j] = ((1.0 if j == 0 else 0.0) - np.exp(-lam0)) / pi0
        # positives
        lam, mu, lp, lpi, a, lf, mx, q, lg_ = self._pos_terms(g, b, nu, w)
        tau = np.exp(a - lf[:, None])
        lr = lg_ - lf[:, None]
        r = np.exp(lr)
        lpm1 = np.concatenate([(-lam)[:, None], lp[:, :-1]], axis=1)
        rp = np.exp(lr + lp).sum(1)
        gl = q * (np.exp(lr + lpm1).sum(1) - rp)
        n = self.n
        EN = (tau * n).sum(1)
        s = np.zeros((self.pos.sum(), self.d))
        s[:, :p] = (gl * lam)[:, None] * self.Xp
        s[:, p:2 * p] = (nu * (self.Sp / mu - EN))[:, None] * self.Xp
        s[:, 2 * p] = (tau * n * (np.log(nu * self.Sp / mu)[:, None] + 1 - digamma(n * nu))).sum(1) - self.Sp / mu
        for j in range(k + 1):
            s[:, 2 * p + 1 + j] = (r[:, j - 1] if j >= 1 else 0.0) - rp
        sc[self.pos] = s
        return sc

    def grad(self, th):
        return self.scores(th).sum(0)

    def hessian(self, th, h=1e-5):
        """Hessian of loglik; central differences, one-sided for w-coordinates sitting at 0."""
        d = len(th)
        H = np.zeros((d, d))
        i0 = 2 * self.p + 1
        g0 = None
        for i in range(d):
            e = np.zeros(d)
            e[i] = h * max(1.0, abs(th[i]))
            if i >= i0 and th[i] < 10 * e[i]:
                e[i] = max(e[i], 1e-5)
                if g0 is None:
                    g0 = self.grad(th)
                H[:, i] = (self.grad(th + e) - g0) / e[i]
            else:
                H[:, i] = (self.grad(th + e) - self.grad(th - e)) / (2 * e[i])
        return 0.5 * (H + H.T)

    # ------------------------------------------------------------------
    def bounds(self, free_w=True):
        p, k = self.p, self.k
        bd = [(-12, 12)] * (2 * p) + [(0.05, 100.0)]
        bd += [(0.0, 0.95)] * (k + 1) if free_w else [(0.0, 0.0)] * (k + 1)
        # reorder: gamma, beta, nu, w
        return bd

    def start0(self):
        p = self.p
        th = np.zeros(self.d)
        P = max(self.pos.mean(), 1e-3)
        lam = -np.log(max(1 - P, 1e-3))
        mu = self.Sp.mean() / (1 + 0.5 * lam) if self.pos.any() else 1.0
        th[0] = np.log(lam)
        th[p] = np.log(mu)
        th[2 * p] = 1.5
        return th

    def fit(self, th0=None, free_w=True, maxiter=400):
        if th0 is None:
            th0 = self.start0()
        th0 = np.array(th0, float)
        bd = self.bounds(free_w)
        if not free_w:
            th0[2 * self.p + 1:] = 0.0
        mm = float(self.m)
        f = lambda t: -self.loglik(t) / mm
        gfun = lambda t: -self.grad(t) / mm
        res = minimize(f, th0, jac=gfun, method='L-BFGS-B', bounds=bd,
                       options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-14, gtol=1e-9))
        return res.x, -res.fun * mm, res

    def fit_full(self, th_null, starts=None):
        """unrestricted MLE; multi-start from null fit."""
        p, k = self.p, self.k
        best = None
        cand = [0.02, 0.08] if starts is None else starts
        for c in cand:
            t0 = th_null.copy()
            t0[2 * p + 1:] = c / (1 + np.arange(k + 1)) ** 0.5
            th, ll, res = self.fit(t0, True)
            if best is None or ll > best[1]:
                best = (th, ll, res)
        # also the null itself is feasible (boundary): ensure ll >= ll0
        return best


def gen_data(rng, m, gam, bet, nu, w, kind='zkip', r_nb=None, p_x=0.5):
    x1 = rng.uniform(size=m)
    x2 = (rng.uniform(size=m) < p_x).astype(float)
    X = np.column_stack([np.ones(m), x1, x2])
    lam = np.exp(X @ gam)
    mu = np.exp(X @ bet)
    if kind == 'nb2':
        G = rng.gamma(r_nb, 1.0 / r_nb, size=m)
        N = rng.poisson(lam * G)
    else:
        w = np.asarray(w, float)
        cw = np.cumsum(w)
        u = rng.uniform(size=m)
        N = rng.poisson(lam)
        for j in range(len(w) - 1, -1, -1):
            lo = cw[j] - w[j]
            idx = (u >= lo) & (u < cw[j])
            N[idx] = j
    S = np.zeros(m)
    pos = N > 0
    S[pos] = rng.gamma(N[pos] * nu, mu[pos] / nu)
    return X, S, N


# ---------------------------------------------------------------- tests
_LU, _LW = laggauss(32)


def laplace_stats(X, S, th0, k_unused=0):
    """S_{n,xi}, T_{n,xi} with xi = Sbar; Gauss-Laguerre 32 nodes. th0 = null fit (gamma,beta,nu,w)."""
    p = X.shape[1]
    g, b, nu = th0[:p], th0[p:2 * p], th0[2 * p]
    lam = np.exp(X @ g)
    mu = np.exp(X @ b)
    xi = S.mean()
    t = _LU / xi                                           # nodes
    wt = _LW / xi
    et = np.exp(-np.outer(S, t))                           # m x 32
    base = 1 + np.outer(mu / nu, t)
    LY = base ** (-nu)
    L0 = np.exp(lam[:, None] * (LY - 1))
    D = (et - L0).sum(0) / np.sqrt(len(S))
    LYp = -(mu / 1.0)[:, None] * base ** (-nu - 1)
    E = (-(S[:, None] + lam[:, None] * LYp) * et).sum(0) / np.sqrt(len(S))
    Sn = (wt * D ** 2).sum()
    Tn = (wt * E ** 2).sum()
    return Sn * xi, Tn / xi


def chibar_weights_and_crit(I_w, alpha=0.05, nsim=10000, rng=None):
    """Mixing weights/critical value of chi-bar^2 for H0: w=0 vs w>=0 using efficient info I_w (efficient info of w).
    Z ~ N(0, I^{-1}); projection onto orthant in I-metric; LR = Z' I Z - min_{c>=0} (Z-c)' I (Z-c).
    enumerate all faces (k+1 <= 4)."""
    import itertools
    rng = rng or np.random.default_rng(0)
    d = I_w.shape[0]
    V = np.linalg.inv(I_w)
    Lc = np.linalg.cholesky(V)
    Z = rng.standard_normal((nsim, d)) @ Lc.T
    best = np.full(nsim, np.inf)
    bestdim = np.zeros(nsim, int)
    for r in range(d + 1):
        for A in itertools.combinations(range(d), r):
            A = list(A)
            if r == 0:
                c = np.zeros((nsim, d))
                ok = np.ones(nsim, bool)
            else:
                IAA = I_w[np.ix_(A, A)]
                # constrained c_A = IAA^{-1} (I Z)_A  where (I Z)_A
                IZ = Z @ I_w                                   # rows: (I z)
                cA = np.linalg.solve(IAA, IZ[:, A].T).T
                c = np.zeros((nsim, d))
                c[:, A] = cA
                ok = (cA > 0).all(1)
            # KKT on complement: gradient (I(Z-c))_B <= 0
            B = [j for j in range(d) if j not in A]
            if B:
                gr = (Z - c) @ I_w
                ok = ok & (gr[:, B] <= 1e-12).all(1)
            dist = np.einsum('ij,jk,ik->i', Z - c, I_w, Z - c)
            sel = ok & (dist < best)
            best[sel] = dist[sel]
            bestdim[sel] = r
    LRsim = np.einsum('ij,jk,ik->i', Z, I_w, Z) - best
    wts = np.bincount(bestdim, minlength=d + 1) / nsim
    return wts, np.quantile(LRsim, 1 - alpha), LRsim
