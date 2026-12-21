"""Repeated random-split evaluation for the dataCar comparison (reviewer M2-M5).
For each split seed: 70/30 split, refit every model on the training part with the hyper-parameters
selected on the original split, common Gamma GLM severity for all two-part models, then compute
test count log-likelihood (count models), RMSE, Tweedie deviance (p=1.5) and ordered Gini (exposure benchmark)."""
import numpy as np, pickle, sys, time, warnings, xgboost as xgb
from scipy.optimize import minimize
warnings.filterwarnings('ignore')
from lib import *
from hyb import Hybrid, feats, softmax

d = load(); X, names = design(d); N = d.numclaims.values; Nf = N.astype(float); S = d.claimcst0.values; e = d.exposure.values
loge = np.log(e); Xe = np.column_stack([X, loge])
F = feats(d); F['exposure'] = e
PW = 1.56949004441626


def tweedie_glm(Xd, S_, ee, p=PW, it=100):
    """Tweedie GLM for the rate S/e with prior weights e (Var S = phi e mu^p), i.e. exposure scales the
    claim frequency, as in the compound Poisson-gamma representation."""
    y = S_ / ee
    b = np.zeros(Xd.shape[1]); b[0] = np.log(S_.sum() / ee.sum())
    for _ in range(it):
        eta = Xd @ b; mu = np.exp(eta)
        W = ee * mu ** (2 - p); z = eta + (y - mu) / mu
        bn = np.linalg.solve(Xd.T @ (Xd * W[:, None]), Xd.T @ (W * z))
        if np.max(np.abs(bn - b)) < 1e-9: b = bn; break
        b = bn
    return b


def z1_we_fit(Xd, NN, ee):
    """Z1IPG with exposure-dependent weights: logit w_c = a_c + b_c log e (c=0,1), Poisson regime reference;
    lambda = e exp(X gamma)."""
    p = Xd.shape[1]; le = np.log(ee); n = len(NN)
    g0 = poisson_irls(Xd, NN.astype(float), le)
    def unpack(th):
        g = th[:p]; a = th[p:p + 2]; b = th[p + 2:p + 4]
        Z = np.column_stack([a[0] + b[0] * le, a[1] + b[1] * le, np.zeros(n)])
        return g, softmax(Z)
    def nll(th):
        g, W = unpack(th); lam = ee * np.exp(Xd @ g)
        pn = np.exp(pois_logpmf(NN, lam)); f0 = (NN == 0) * 1.0; f1 = (NN == 1) * 1.0
        pi = W[:, 0] * f0 + W[:, 1] * f1 + W[:, 2] * pn
        dg = Xd.T @ (W[:, 2] * pn * (NN - lam) / pi)
        d0 = W[:, 0] * (f0 / pi - 1); d1 = W[:, 1] * (f1 / pi - 1)
        grad = np.r_[dg, d0.sum(), d1.sum(), (d0 * le).sum(), (d1 * le).sum()]
        return -np.log(pi).sum() / n, -grad / n
    best = None
    for st in ([np.log(.4 / .59), np.log(.01 / .59)], [-3., -4.]):
        th0 = np.r_[g0, st, 0., 0.]
        r = minimize(nll, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10))
        if best is None or r.fun < best.fun: best = r
    return best.x, unpack


def z1_we_parts(th, unpack, Xd, ee, NN=None):
    g, W = unpack_eval(th, Xd, ee, Xd.shape[1])
    lam = ee * np.exp(Xd @ g)
    EN = W[:, 2] * lam + W[:, 1]
    ll = None
    if NN is not None:
        pn = np.exp(pois_logpmf(NN, lam)); pi = W[:, 0] * (NN == 0) + W[:, 1] * (NN == 1) + W[:, 2] * pn
        ll = np.log(pi).sum()
    return EN, ll


def unpack_eval(th, Xd, ee, p):
    le = np.log(ee); n = len(ee); g = th[:p]; a = th[p:p + 2]; b = th[p + 2:p + 4]
    Z = np.column_stack([a[0] + b[0] * le, a[1] + b[1] * le, np.zeros(n)])
    return g, softmax(Z)


# ---- Scheme A custom-objective count booster (ex1.py, constant start)
def parts(Nn, lam, w):
    q = 1 - w.sum(); pn = np.exp(pois_logpmf(Nn, lam)); pi = q * pn
    for j in range(len(w)): pi = pi + w[j] * (Nn == j)
    rho = q * pn / pi
    tau = np.column_stack([w[j] * (Nn == j) / pi for j in range(len(w))]) if len(w) else np.zeros((len(Nn), 0))
    return pi, rho, tau


def xgbz_fit(k, dep, lr, rounds, itr, B=5):
    NN = N[itr]; ee = e[itr]; Xg = X[itr][:, :1]
    g = poisson_irls(Xg, NN.astype(float), np.log(ee)); w = np.zeros(0)
    if k >= 0:
        th, _ = Freq('z', Xg, NN, ee, k).fit(np.r_[g, np.full(k + 1, 0.02)]); g = th[:1]; w = th[1:]
    st = dict(w=w.copy()); NNf = NN.astype(float)
    dtr = xgb.DMatrix(F.iloc[itr], base_margin=np.log(ee) + g[0])
    def obj(pr, dm):
        lam = np.exp(pr); _, rho, _ = parts(NN, lam, st['w']); return rho * (lam - NNf), np.maximum(rho * lam, 1e-8)
    prm = dict(max_depth=dep, eta=lr, reg_lambda=1.0, min_child_weight=1.0, tree_method='hist', verbosity=0, nthread=1, seed=1)
    bst = None; tot = 0
    while tot < rounds:
        bst = xgb.train(prm, dtr, B, obj=obj, xgb_model=bst); tot += B
        lam = np.exp(bst.predict(dtr, output_margin=True)); _, _, tau = parts(NN, lam, st['w'])
        if k >= 0: st['w'] = tau.mean(0)
    return dict(bst=bst, g0=g[0], w=st['w'])


def xgbz_pred(m, idx):
    lam = np.exp(m['bst'].predict(xgb.DMatrix(F.iloc[idx], base_margin=np.log(e[idx]) + m['g0']), output_margin=True))
    w = m['w']; q = 1 - w.sum(); EN = q * lam + sum(j * w[j] for j in range(1, len(w)))
    pi, _, _ = parts(N[idx], lam, w); return EN, np.log(pi).sum()


def run(seed):
    t0 = time.time()
    tr, te = split(len(d), seed=seed)
    b, nu, _ = gamma_severity(X[tr], N[tr], S[tr]); mu = np.exp(X @ b)
    P = {}; LL = {}
    # Scheme B / single-index
    bt = tweedie_glm(X[tr], S[tr], e[tr]); P['TwGLM'] = e[te] * np.exp(X[te] @ bt)
    bte = tweedie_glm(Xe[tr], S[tr], e[tr]); P['TwGLM-e'] = e[te] * np.exp(Xe[te] @ bte)
    # parametric frequency x Gamma GLM
    for nm, kind, k, Xd, off in (('CPG', 'pois', None, X, e), ('NB2', 'nb2', None, X, e), ('Z1IPG', 'z', 1, X, e),
                                 ('Pois-e', 'pois', None, Xe, np.ones(len(e))), ('Z1IPG-e', 'z', 1, Xe, np.ones(len(e)))):
        f = Freq(kind, Xd[tr], N[tr], off[tr], k); th, _ = f.fit()
        P[nm] = f.mean(th, Xd[te], off[te]) * mu[te]; LL[nm] = Freq(kind, Xd[te], N[te], off[te], k).loglik(th)
    th, up = z1_we_fit(X[tr], N[tr], e[tr]); EN, ll = z1_we_parts(th, up, X[te], e[te], N[te])
    P['Z1IPG-w(e)'] = EN * mu[te]; LL['Z1IPG-w(e)'] = ll
    # boosted
    yS = S
    for nm, obj, extra, y, dep, lr, nr in (('TweedieXGB', 'reg:tweedie', dict(tweedie_variance_power=PW), S, 3, .05, 172),
                                           ('PoissonXGB', 'count:poisson', {}, Nf, 3, .05, 245)):
        pr = dict(objective=obj, max_depth=dep, eta=lr, tree_method='hist', verbosity=0, nthread=1, seed=1, **extra)
        bst = xgb.train(pr, xgb.DMatrix(F.iloc[tr], label=y[tr], base_margin=loge[tr]), nr)
        pred = bst.predict(xgb.DMatrix(F.iloc[te], base_margin=loge[te]))
        if nm == 'TweedieXGB': P[nm] = pred
        else:
            P[nm] = pred * mu[te]; LL[nm] = pois_logpmf(N[te], pred).sum()
    for nm, k, dep, lr, nr in (('XGB-CPG', -1, 3, .05, 55), ('XGB-Z0IPG', 0, 3, .1, 25), ('XGB-Z1IPG', 1, 2, .05, 210)):
        m = xgbz_fit(k, dep, lr, nr, tr); EN, ll = xgbz_pred(m, te); P[nm] = EN * mu[te]; LL[nm] = ll
    for k, dep, lr, nr in ((0, 2, .05, 440), (1, 2, .05, 40), (2, 4, .1, 10)):
        h = Hybrid(k, depth=dep, lr=lr).fit(X[tr], F.iloc[tr], N[tr], e[tr], max_rounds=nr)
        W, lam = h.predict_parts(X[te], F.iloc[te], e[te])
        P[f'Hyb{k}'] = h.mean_count(X[te], F.iloc[te], e[te]) * mu[te]; LL[f'Hyb{k}'] = h.ll(N[te], lam, W)
    M = {nm: metrics(S[te], g, e[te]) for nm, g in P.items()}
    for nm in LL: M[nm]['ll'] = float(LL[nm])
    print(seed, 'done', round(time.time() - t0), {k: round(100 * v['gini'], 1) for k, v in M.items()}, flush=True)
    return dict(seed=seed, M=M, ntr=len(tr), nte=len(te), npos_te=int((N[te] > 0).sum()))


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]]
    for s in seeds:
        r = run(s)
        pickle.dump(r, open(f'cv/cv_{s}.pkl', 'wb'))
