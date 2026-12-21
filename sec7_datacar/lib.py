import numpy as np, pandas as pd
from scipy.special import gammaln, digamma, polygamma, expit
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

import os
CSV = os.environ.get('DATACAR_CSV', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'DataCar.csv'))
BODY = {'SEDAN': 'Sedan', 'HBACK': 'Hatchback', 'STNWG': 'StationWagon', 'UTE': 'UteTruck', 'TRUCK': 'UteTruck'}


def load():
    d = pd.read_csv(CSV, sep=';', decimal=',', index_col=0)
    d['body'] = d.veh_body.map(BODY).fillna('Other')
    return d


def design(d):
    cols = {'veh_value': d.veh_value.values.astype(float)}
    names = ['intercept', 'veh_value']
    X = [np.ones(len(d)), cols['veh_value']]
    for var, base in (('body', 'Sedan'), ('veh_age', 1), ('gender', 'F'), ('area', 'A'), ('agecat', 1)):
        for lev in sorted(d[var].unique(), key=str):
            if lev == base:
                continue
            X.append((d[var] == lev).values.astype(float)); names.append(f'{var}={lev}')
    return np.column_stack(X), names


def split(n, seed=20261220):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    ntr = int(round(0.7 * n))
    return perm[:ntr], perm[ntr:]


# ---------------------------------------------------------------- GLMs
def poisson_irls(X, y, off, w=None, beta=None, it=50, tol=1e-10):
    n, p = X.shape
    w = np.ones(n) if w is None else w
    b = np.zeros(p) if beta is None else beta.copy()
    if beta is None:
        b[0] = np.log(max((w * y).sum() / (w * np.exp(off)).sum(), 1e-8))
    for _ in range(it):
        eta = X @ b + off; mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        W = w * mu
        A = X.T @ (X * W[:, None]); bnew = np.linalg.solve(A, X.T @ (W * z))
        if np.max(np.abs(bnew - b)) < tol: b = bnew; break
        b = bnew
    return b


def gamma_severity(X, N, S):
    """exact MLE of (beta, nu): S|N=n ~ Gamma(n nu, mean n mu)."""
    pos = N > 0
    Xp, n, s = X[pos], N[pos].astype(float), S[pos]
    y = s / n
    b = np.zeros(X.shape[1]); b[0] = np.log(y.mean())
    for _ in range(100):
        mu = np.exp(Xp @ b)
        W = n * np.ones_like(mu) * 1.0       # weights n; IRLS for gamma/log: weight n, z = eta + (y-mu)/mu
        z = Xp @ b + (y - mu) / mu
        A = Xp.T @ (Xp * W[:, None]); bnew = np.linalg.solve(A, Xp.T @ (W * z))
        if np.max(np.abs(bnew - b)) < 1e-10: b = bnew; break
        b = bnew
    mu = np.exp(Xp @ b)
    ll = lambda nu: np.sum(n * nu * np.log(nu / mu) - gammaln(n * nu) + (n * nu - 1) * np.log(s) - nu * s / mu)
    r = minimize_scalar(lambda v: -ll(np.exp(v)), bounds=(-3, 4), method='bounded', options=dict(xatol=1e-10))
    nu = float(np.exp(r.x))
    return b, nu, ll(nu)


def sev_ll(X, N, S, b, nu):
    pos = N > 0
    n = N[pos].astype(float); s = S[pos]; mu = np.exp(X[pos] @ b)
    return np.sum(n * nu * np.log(nu / mu) - gammaln(n * nu) + (n * nu - 1) * np.log(s) - nu * s / mu)


# ---------------------------------------------------------------- count models
def pois_logpmf(n, lam):
    return -lam + n * np.log(lam) - gammaln(n + 1)


class Freq:
    """count models with offset log e, log mean = X g."""
    def __init__(self, kind, X, N, e, k=None):
        self.kind, self.X, self.N, self.e, self.k = kind, X, N.astype(float), e, k
        self.p = X.shape[1]

    # parameter layout: g (p) then extras
    def npar(self):
        k = self.kind
        return {'pois': self.p, 'nb2': self.p + 1, 'gp': self.p + 1, 'z': self.p + self.k + 1, 'hurdle': 2 * self.p}[k]

    def ll_vec(self, th, X=None, N=None, e=None):
        X = self.X if X is None else X; N = self.N if N is None else N; e = self.e if e is None else e
        p = self.p; kind = self.kind
        g = th[:p]; lam = e * np.exp(X @ g)
        if kind == 'pois':
            return pois_logpmf(N, lam)
        if kind == 'nb2':
            a = np.exp(th[p]); r = 1 / a
            return gammaln(N + r) - gammaln(r) - gammaln(N + 1) + r * np.log(r / (r + lam)) + N * np.log(lam / (r + lam))
        if kind == 'gp':
            a = th[p]  # GP-2 (Famoye) mean lam, alpha>-? use alpha>=0 via exp
            a = np.exp(a)
            t = lam / (1 + a * lam)
            return N * np.log(t) + (N - 1) * np.log1p(a * N) - gammaln(N + 1) - lam * (1 + a * N) / (1 + a * lam)
        if kind == 'z':
            w = th[p:]; q = 1 - w.sum()
            pn = np.exp(pois_logpmf(N, lam))
            pi = q * pn
            for j in range(len(w)):
                pi = pi + w[j] * (N == j)
            return np.log(pi)
        if kind == 'hurdle':
            g2 = th[p:]
            lam2 = e * np.exp(X @ g2)
            lam1 = lam
            lz = -lam1
            l1 = np.log(-np.expm1(-lam1))
            ltp = pois_logpmf(N, lam2) - np.log(-np.expm1(-lam2)) + l1
            return np.where(N == 0, lz, ltp)

    def loglik(self, th):
        v = self.ll_vec(th); s = v.sum()
        return s if np.isfinite(s) else -1e12

    def mean(self, th, X, e):
        p = self.p; g = th[:p]; lam = e * np.exp(X @ g); kind = self.kind
        if kind in ('pois', 'nb2', 'gp'): return lam
        if kind == 'z':
            w = th[p:]; q = 1 - w.sum(); return q * lam + sum(j * w[j] for j in range(len(w)))
        if kind == 'hurdle':
            g2 = th[p:]; lam2 = e * np.exp(X @ g2)
            return (1 - np.exp(-lam)) * lam2 / (1 - np.exp(-lam2))

    def fit(self, th0=None, free=None):
        p = self.p; kind = self.kind
        if th0 is None:
            g0 = poisson_irls(self.X, self.N, np.log(self.e))
            if kind == 'pois': th0 = g0
            elif kind in ('nb2', 'gp'): th0 = np.r_[g0, np.log(0.1)]
            elif kind == 'z': th0 = np.r_[g0, np.full(self.k + 1, 0.01)]
            elif kind == 'hurdle':
                # logistic start
                th0 = np.r_[np.r_[np.log(0.07), np.zeros(p - 1)], g0]
        bd = [(-15, 15)] * p
        if kind in ('nb2', 'gp'): bd += [(-12, 5)]
        if kind == 'z': bd += [(0, 0.95)] * (self.k + 1)
        if kind == 'hurdle': bd = [(-15, 15)] * (2 * p)
        if free is not None:                 # fix some params (profile): dict idx->value
            th0 = th0.copy()
            for i, v in free.items(): th0[i] = v; bd[i] = (v, v)
        n = len(self.N)
        r = minimize(lambda t: -self.loglik(t) / n, th0, jac=(lambda t: -self.score(t).sum(0) / n) if self.has_score() else None,
                     method='L-BFGS-B', bounds=bd, options=dict(maxiter=2000, maxfun=5000, ftol=1e-15, gtol=1e-9))
        self.th = r.x; self.ll = -r.fun * n
        return r.x, self.ll

    def has_score(self): return self.kind in ('pois', 'z')

    def score(self, th):
        p = self.p; X = self.X; N = self.N; e = self.e
        lam = e * np.exp(X @ th[:p])
        if self.kind == 'pois':
            return (N - lam)[:, None] * X
        w = th[p:]; q = 1 - w.sum()
        pn = np.exp(pois_logpmf(N, lam)); pi = q * pn
        for j in range(len(w)): pi = pi + w[j] * (N == j)
        sc = np.zeros((len(N), p + len(w)))
        sc[:, :p] = (q * pn * (N - lam) / pi)[:, None] * X
        for j in range(len(w)):
            sc[:, p + j] = ((N == j) - pn) / pi
        return sc

    def hess(self, th, h=1e-4):
        d = len(th); H = np.zeros((d, d))
        f = lambda t: self.numgrad(t)
        for i in range(d):
            ei = np.zeros(d); ei[i] = h
            H[:, i] = (f(th + ei) - f(th - ei)) / (2 * h)
        return 0.5 * (H + H.T)

    def numgrad(self, th, h=1e-5):
        if self.has_score(): return self.score(th).sum(0)
        d = len(th); g = np.zeros(d)
        for i in range(d):
            ei = np.zeros(d); ei[i] = h
            g[i] = (self.loglik(th + ei) - self.loglik(th - ei)) / (2 * h)
        return g


# ---------------------------------------------------------------- metrics
def tweedie_dev(S, g, p=1.5):
    g = np.maximum(g, 1e-8)
    t1 = np.where(S > 0, S ** (2 - p) / ((1 - p) * (2 - p)), 0.0)
    return 2 * (t1 - S * g ** (1 - p) / (1 - p) + g ** (2 - p) / (2 - p))


def ordered_gini(S, g, e):
    """Frees ordered Gini: sort by relativity g/e, benchmark = exposure."""
    o = np.argsort(g / e, kind='mergesort')
    cb = np.cumsum(e[o]) / e.sum(); cs = np.cumsum(S[o]) / S.sum()
    cb = np.r_[0, cb]; cs = np.r_[0, cs]
    return 1 - 2 * np.sum(0.5 * (cs[1:] + cs[:-1]) * np.diff(cb)), cb, cs


def metrics(S, g, e):
    return dict(rmse=float(np.sqrt(np.mean((S - g) ** 2))), dev=float(np.mean(tweedie_dev(S, g))), gini=float(ordered_gini(S, g, e)[0]))


# ---------------------------------------------------------------- Scheme B (aggregate cost) likelihood with exposure
class SB:
    def __init__(self, N_unused, S, e, X, M=12):
        self.S, self.e, self.X, self.M = S, e, X, M
        self.pos = S > 0
        self.Sp = S[self.pos]; self.ep = e[self.pos]; self.Xp = X[self.pos]
        self.n = np.arange(1, M + 1)[None, :]
        self.lgn1 = gammaln(self.n + 1.0)
        self.logS = np.log(self.Sp)

    def ll_lam_mu_nu(self, lam, mu, nu, w0=None):
        """w=0 compound Poisson-gamma loglik given per-obs lam, mu (arrays on all obs) and nu"""
        l0 = lam[~self.pos]
        lp_ = lam[self.pos]; mp_ = mu[self.pos]
        lp = -lp_[:, None] + self.n * np.log(lp_)[:, None] - self.lgn1
        lg = (self.n * nu * (np.log(nu) - np.log(mp_)[:, None]) - gammaln(self.n * nu)
              + (self.n * nu - 1) * self.logS[:, None] - nu * (self.Sp / mp_)[:, None])
        a = lp + lg; mx = a.max(1, keepdims=True)
        return -l0.sum() + (mx[:, 0] + np.log(np.exp(a - mx).sum(1))).sum()

    def ll_cpg(self, th):
        p = self.X.shape[1]
        g, b, nu = th[:p], th[p:2 * p], np.exp(th[2 * p])
        lam = self.e * np.exp(self.X @ g); mu = np.exp(self.X @ b)
        v = self.ll_lam_mu_nu(lam, mu, nu)
        return v if np.isfinite(v) else -1e12

    def tw_map(self, th):
        p = self.X.shape[1]
        thx, pw, phi = th[:p], 1 + 1 / (1 + np.exp(-th[p])) , np.exp(th[p + 1])   # p in (1,2)
        muT = np.exp(self.X @ thx)
        lam = self.e * muT ** (2 - pw) / (phi * (2 - pw)); mu = phi * (2 - pw) * muT ** (pw - 1); nu = (2 - pw) / (pw - 1)
        return lam, mu, nu, pw

    def ll_tw(self, th):
        lam, mu, nu, pw = self.tw_map(th)
        v = self.ll_lam_mu_nu(lam, mu, nu)
        return v if np.isfinite(v) else -1e12
