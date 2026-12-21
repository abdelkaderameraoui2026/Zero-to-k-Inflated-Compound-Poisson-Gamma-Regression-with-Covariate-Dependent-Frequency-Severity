import pickle, glob, numpy as np
from lib import *
R = pickle.load(open('step2.pkl', 'rb')); names = R['names']; P = len(names)
th0 = R['fits']['Z1IPG']['th']; b0, nu0 = R['beta'], R['nu']
out = sum([pickle.load(open(f, 'rb')) for f in sorted(glob.glob('semisyn/ss_*.pkl'))], [])
TH = np.array([o['th'] for o in out]); SE = np.array([o['se'] for o in out])
B = np.array([o['b'] for o in out]); NU = np.array([o['nu'] for o in out])
print('R', len(out))
rows = {}
def summ(name, est, se, true):
    bias = est.mean() - true; rmse = np.sqrt(((est - true) ** 2).mean()); sd = est.std(ddof=1)
    cp = np.mean(np.abs(est - true) <= 1.96 * se) * 100 if se is not None else np.nan
    mse = se.mean() if se is not None else np.nan
    rows[name] = (true, bias, rmse, sd, mse, cp)
    print(f'{name:18s} true {true:8.4f} bias {bias:+.4f} rmse {rmse:.4f} sd {sd:.4f} meanSE {mse:.4f} CP {cp:5.1f}')
summ('w0', TH[:, P], SE[:, P], th0[P]); summ('w1', TH[:, P + 1], SE[:, P + 1], th0[P + 1])
for j in range(P):
    summ('gamma:' + names[j], TH[:, j], SE[:, j], th0[j])
cps = np.array([rows['gamma:' + n][5] for n in names])
print('gamma coverage: mean', cps.mean(), 'min', cps.min(), 'max', cps.max())
summ('nu', NU, None, nu0)
print('zero w0 estimates', np.mean(TH[:, P] < 1e-6), 'zero w1', np.mean(TH[:, P + 1] < 1e-6))
pickle.dump(dict(rows=rows, cps=cps, R=len(out), zero=(np.mean(TH[:, P] < 1e-6), np.mean(TH[:, P + 1] < 1e-6))), open('semisyn_agg.pkl', 'wb'))
