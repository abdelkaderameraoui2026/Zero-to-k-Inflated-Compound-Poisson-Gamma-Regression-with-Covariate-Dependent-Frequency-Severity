"""Semi-synthetic Scheme A simulation at the dataCar design (reviewer T7): real covariates (p=20) and
exposures of the training sample, counts drawn from the fitted Z1IPG (gamma-hat, w-hat), severities from
the fitted Gamma GLM. Each replicate refits the Z1IPG count model and the Gamma severity GLM and records
estimates, Wald standard errors (observed information) and 95% coverage."""
import numpy as np, pickle, sys, warnings
warnings.filterwarnings('ignore')
from lib import *

R = pickle.load(open('step2.pkl', 'rb'))
d = load(); X, names = design(d); N = d.numclaims.values; e = d.exposure.values
tr = R['tr']; Xtr, etr = X[tr], e[tr]; P = X.shape[1]
th0 = R['fits']['Z1IPG']['th']; g0, w0 = th0[:P], th0[P:]; b0, nu0 = R['beta'], R['nu']


def draw(rng):
    lam = etr * np.exp(Xtr @ g0); n = len(lam)
    u = rng.uniform(size=n); q = 1 - w0.sum()
    Nn = rng.poisson(lam)
    Nn = np.where(u < w0[0], 0, np.where(u < w0[0] + w0[1], 1, Nn))
    mu = np.exp(Xtr @ b0)
    S = np.where(Nn > 0, rng.gamma(np.maximum(Nn, 1) * nu0, mu / nu0), 0.0)
    return Nn, S


def one(rep):
    rng = np.random.default_rng([20261221, rep])
    Nn, S = draw(rng)
    f = Freq('z', Xtr, Nn, etr, 1); th, ll = f.fit(np.r_[g0, w0])
    H = f.hess(th); V = np.linalg.inv(-H) if np.all(np.linalg.eigvalsh(-H) > 0) else np.linalg.pinv(-H)
    se = np.sqrt(np.abs(np.diag(V)))
    b, nu, _ = gamma_severity(Xtr, Nn, S)
    return dict(rep=rep, th=th, se=se, b=b, nu=nu)


if __name__ == '__main__':
    reps = range(int(sys.argv[1]), int(sys.argv[2]))
    out = [one(r) for r in reps]
    pickle.dump(out, open(f'semisyn/ss_{sys.argv[1]}.pkl', 'wb'))
