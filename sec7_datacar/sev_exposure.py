"""Sensitivity of the dataCar comparison to an exposure effect in the severity (Section 7, paragraph 4).
usage: mkdir -p cv_sev; python3 sev_exposure.py cv 1 2 ... 20   -> cv_sev/sev_<seed>.pkl  (same splits, models and hyper-parameters as cv10.py)
       python3 sev_exposure.py wald            -> sev_wald.pkl           (robust and exposure-adjusted Wald tests, Gamma diagnostics)
       python3 sev_exposure.py agg             -> sev_agg.pkl            (table)
Every two-part model of cv10.py is evaluated twice: with the Gamma GLM severity of the paper (design X) and with
log(exposure) added to that GLM (design Xe). The frequency parts are identical in the two versions."""
import sys, glob, pickle, numpy as np
from scipy.stats import t as tdist, chi2, norm, gamma as gam
from scipy.special import polygamma, digamma
import cv10
from cv10 import *
SINGLE = ('TwGLM', 'TwGLM-e', 'TweedieXGB')


def run_sev(seed):
    cap = []
    orig = metrics
    def hook(S_, g, e_): cap.append(np.array(g, float)); return orig(S_, g, e_)
    cv10.metrics = hook
    r = run(seed); cv10.metrics = orig
    tr, te = split(len(d), seed=seed)
    b0, _, l0 = gamma_severity(X[tr], N[tr], S[tr]); b1, nu1, l1 = gamma_severity(Xe[tr], N[tr], S[tr])
    ratio = np.exp(Xe[te] @ b1 - X[te] @ b0)
    out = {}
    for nm, g in zip(list(r['M']), cap):
        out[nm] = r['M'][nm]
        if nm not in SINGLE: out[nm + '|e'] = orig(S[te], g * ratio, e[te])
    A = np.column_stack([np.ones(len(e)), loge]); bt = tweedie_glm(A[tr], S[tr], e[tr])
    out['ExpoOnly'] = orig(S[te], e[te] * np.exp(A[te] @ bt), e[te])
    return dict(seed=seed, M=out, coef=b1[-1], nu=nu1, lr=2 * (l1 - l0), ntr=len(tr), nte=len(te))


def stacked(Xd, off, tr):
    """gamma-hat, beta-hat, nu-hat with model-based and sandwich covariance (policy-level influence functions)."""
    A = Xd[tr]; n = Nf[tr]; s = S[tr]; of = off[tr]; p = A.shape[1]
    g = poisson_irls(A, n, of); lam = np.exp(A @ g + of)
    b, nu, ll = gamma_severity(A, N[tr], S[tr]); mu = np.exp(A @ b); pos = n > 0
    Ig = A.T @ (A * lam[:, None]); Ib = nu * A.T @ (A * lam[:, None])
    sg = (n - lam)[:, None] * A; sb = (nu * (s / mu - n))[:, None] * A
    sn = np.zeros(len(n)); q = pos
    sn[q] = n[q] * (np.log(nu * s[q] / mu[q]) + 1 - digamma(n[q] * nu)) - s[q] / mu[q]
    Hb = nu * A.T @ (A * (s / mu)[:, None])            # observed information for the sandwich bread
    Hn = (n[q] ** 2 * polygamma(1, n[q] * nu) - n[q] / nu).sum()
    Hnb = -((s / mu - n)[:, None] * A).sum(0)
    B = np.zeros((2 * p + 1,) * 2); B[:p, :p] = Ig; B[p:2*p, p:2*p] = Hb; B[-1, -1] = Hn; B[-1, p:2*p] = Hnb; B[p:2*p, -1] = Hnb
    U = np.column_stack([sg, sb, sn]); Bi = np.linalg.inv(B); Vr = Bi @ (U.T @ U) @ Bi
    nn = np.arange(1, 40)[None, :]
    Inu = (np.exp(pois_logpmf(nn, lam[:, None])) * (nn ** 2 * polygamma(1, nn * nu) - nn / nu)).sum()
    Vm = np.zeros_like(B); Vm[:p, :p] = np.linalg.inv(Ig); Vm[p:2*p, p:2*p] = np.linalg.inv(Ib); Vm[-1, -1] = 1 / Inu
    return g, b, nu, Vm, Vr, ll


def wald(g, b, nu, V, cols, shift=None):
    p = len(g); sh = np.zeros(p) if shift is None else shift
    dl = (g - sh - nu * b)[cols]; J = np.zeros((len(cols), 2 * p + 1))
    for i, c in enumerate(cols): J[i, c] = 1; J[i, p + c] = -nu; J[i, -1] = -b[c]
    Vd = J @ V @ J.T; W = dl @ np.linalg.solve(Vd, dl)
    return dict(W=W, df=len(cols), p=chi2.sf(W, len(cols)), z=dl / np.sqrt(np.diag(Vd)), delta=dl)


def do_wald():
    tr, te = split(len(d)); R = {}
    z0 = np.zeros(len(e))
    g, b, nu, Vm, Vr, l0 = stacked(X, loge, tr); c = list(range(1, 20))
    R['offset_model'] = wald(g, b, nu, Vm, c); R['offset_robust'] = wald(g, b, nu, Vr, c)
    g, b, nu, Vm, Vr, l1 = stacked(Xe, z0, tr); sh = np.zeros(21); sh[20] = 1.0
    R['free_model'] = wald(g, b, nu, Vm, c); R['free_robust'] = wald(g, b, nu, Vr, c)
    R['loge_model'] = wald(g, b, nu, Vm, [20], sh); R['loge_robust'] = wald(g, b, nu, Vr, [20], sh)
    p = 21
    R['coef'] = dict(gam_e=g[20], beta_e=b[20], se_beta_m=Vm[p+20, p+20] ** .5, se_beta_r=Vr[p+20, p+20] ** .5, nu=nu, LR=2 * (l1 - l0),
                     se_nu_m=Vm[-1, -1] ** .5, se_nu_r=Vr[-1, -1] ** .5)
    # Gamma diagnostics on the training claims
    A = Xe[tr]; n = N[tr]; s = S[tr]; q = n > 0; mu = np.exp(A[q] @ b); y = s[q]; n1 = n[q]
    one = n1 == 1; F = gam.cdf(y, n1 * nu, scale=mu / nu)
    rng = np.random.default_rng(20261221); sim = gam.rvs(np.tile(n1 * nu, (400, 1)), scale=np.tile(mu / nu, (400, 1)), random_state=rng)
    qs = [.1, .25, .5, .75, .9, .95, .99]
    R['gamma'] = dict(n=int(q.sum()), min=y.min(), near200=np.mean(np.abs(y - 200) <= 2), below200_fit=np.mean(gam.cdf(200, n1 * nu, scale=mu / nu)),
                      qs=qs, obs=np.quantile(y, qs), fit=np.quantile(sim, qs), pit=np.quantile(F, qs))
    pickle.dump(R, open('sev_wald.pkl', 'wb'))
    for k, v in R.items(): print(k, {a: (np.round(x, 3) if not isinstance(x, float) else float(f'{x:.4g}')) for a, x in v.items()})


def agg():
    Rs = [pickle.load(open(f'cv_sev/sev_{s}.pkl', 'rb')) for s in range(1, 21)]; J = len(Rs)
    A = {m: {k: np.array([r['M'][m][k] for r in Rs]) for k in ('gini', 'dev', 'rmse')} for m in Rs[0]['M']}
    print('coef', np.mean([r['coef'] for r in Rs]), np.std([r['coef'] for r in Rs], ddof=1))
    for m in A: print(f"{m:14s} {100*A[m]['gini'].mean():5.1f} ({100*A[m]['gini'].std(ddof=1):.1f}) dev {np.median(A[m]['dev']):.2f} max {A[m]['dev'].max():.1f}")
    def ci(a, b):
        x = 100 * (A[a]['gini'] - A[b]['gini']); h = tdist.ppf(.975, J - 1) * np.sqrt((1 / J + Rs[0]['nte'] / Rs[0]['ntr']) * x.var(ddof=1))
        print(f"{a} - {b}: {x.mean():+.2f} [{x.mean()-h:+.2f},{x.mean()+h:+.2f}] wins {(x>0).sum()}")
    two = [m for m in A if m.endswith('|e')]
    for m in two: ci(m, 'TwGLM-e')
    for m in ('Pois-e|e', 'Z1IPG|e', 'Z1IPG-e|e', 'Hyb1|e', 'XGB-CPG|e', 'XGB-Z1IPG|e'): ci(m, m[:-2])
    for a, b in (('Z1IPG|e', 'Pois-e|e'), ('Z1IPG-e|e', 'Pois-e|e'), ('Hyb1|e', 'Pois-e|e'), ('Hyb1|e', 'XGB-CPG|e'), ('XGB-Z1IPG|e', 'XGB-CPG|e'), ('Hyb1|e', 'TweedieXGB'), ('XGB-Z1IPG|e', 'TweedieXGB'),
                 ('PoissonXGB|e','TweedieXGB'),('XGB-CPG|e','TweedieXGB'),('PoissonXGB','TweedieXGB'),('XGB-CPG','TweedieXGB'),('XGB-Z0IPG','TweedieXGB'),('Hyb2','TweedieXGB'),('TwGLM-e', 'ExpoOnly'), ('Pois-e|e', 'ExpoOnly'), ('Z1IPG|e', 'ExpoOnly'), ('Pois-e', 'ExpoOnly'), ('Z1IPG', 'ExpoOnly')): ci(a, b)
    pickle.dump(A, open('sev_agg.pkl', 'wb'))


if __name__ == '__main__':
    if sys.argv[1] == 'cv':
        for s_ in map(int, sys.argv[2:]): pickle.dump(run_sev(s_), open(f'cv_sev/sev_{s_}.pkl', 'wb'))
    elif sys.argv[1] == 'wald': do_wald()
    else: agg()
