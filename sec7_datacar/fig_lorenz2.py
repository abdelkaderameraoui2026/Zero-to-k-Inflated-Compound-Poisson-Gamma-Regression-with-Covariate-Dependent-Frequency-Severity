"""Figure 1 (revised): ordered Lorenz curves on the original hold-out sample with distinct line styles,
and the difference Tweedie XGBoost minus hybrid k=1 with a pointwise bootstrap band."""
import pickle, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.argv = ['x']
exec(open('cv10.py').read().split("if __name__")[0])
R = pickle.load(open('step2.pkl', 'rb')); OUT, PRED = pickle.load(open('ml.pkl', 'rb'))
tr, te = R['tr'], R['te']; Ste, ete = S[te], e[te]
bte = tweedie_glm(Xe[tr], S[tr], e[tr])
G = {'Tweedie GLM (offset log e)': R['tweedie']['gte'],
     'Tweedie GLM (free coefficient on log e)': e[te] * np.exp(Xe[te] @ bte),
     'ZkIPG GLM, k=1 (offset log e)': R['fits']['Z1IPG']['gte'],
     'Tweedie XGBoost': PRED['TweedieXGB'],
     'Hybrid EM-XGBoost, k=1': PRED['Hyb1']}
sty = {'Tweedie GLM (offset log e)': dict(color='#666666', ls=(0, (1, 1.5)), lw=1.6),
       'Tweedie GLM (free coefficient on log e)': dict(color='#1f77b4', ls='-', lw=1.6),
       'ZkIPG GLM, k=1 (offset log e)': dict(color='#2ca02c', ls=(0, (6, 2)), lw=1.6),
       'Tweedie XGBoost': dict(color='#d62728', ls=(0, (3, 1, 1, 1)), lw=1.6),
       'Hybrid EM-XGBoost, k=1': dict(color='#000000', ls='-', lw=1.0)}
mk = {'Tweedie GLM (offset log e)': 'o', 'Tweedie GLM (free coefficient on log e)': 's', 'ZkIPG GLM, k=1 (offset log e)': '^',
      'Tweedie XGBoost': 'D', 'Hybrid EM-XGBoost, k=1': 'x'}
grid = np.linspace(0, 1, 201)
n = len(te)
def lc(g, i=None):
    i = np.arange(n) if i is None else i
    gi, cb, cs = ordered_gini(Ste[i], g[i], ete[i]); return np.interp(grid, cb, cs), gi
plt.rcParams.update({'font.size': 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
ax[0].plot([0, 1], [0, 1], color='#999999', lw=0.8)
for k, g in G.items():
    c, gi = lc(g)
    ax[0].plot(grid, c, label=f'{k}  (Gini {100*gi:.1f}%)', **sty[k])
    ax[0].plot(grid[20::40], c[20::40], marker=mk[k], ls='none', color=sty[k]['color'], ms=5)
ax[0].set_xlabel('Cumulative share of exposure'); ax[0].set_ylabel('Cumulative share of losses')
ax[0].set_title('Ordered Lorenz curves, hold-out sample', fontsize=10)
ax[0].legend(fontsize=7.5, frameon=True, framealpha=0.9, loc='upper left')
rng = np.random.default_rng(7); idx = [rng.integers(0, n, n) for _ in range(500)]
dd = np.array([lc(G['Tweedie XGBoost'], i)[0] - lc(G['Hybrid EM-XGBoost, k=1'], i)[0] for i in idx])
lo, hi = np.quantile(dd, [.025, .975], axis=0)
d0 = lc(G['Tweedie XGBoost'])[0] - lc(G['Hybrid EM-XGBoost, k=1'])[0]
ax[1].fill_between(grid, lo, hi, color='#cccccc', label='pointwise 95% bootstrap band')
ax[1].plot(grid, d0, color='#d62728', lw=1.6, label='Tweedie XGBoost minus hybrid (k=1)')
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xlabel('Cumulative share of exposure'); ax[1].set_ylabel('Difference of Lorenz curves')
ax[1].set_title('Difference of two curves', fontsize=10); ax[1].legend(fontsize=8, frameon=True, loc='upper left')
for a in ax: a.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig('Lorenz_curve_revised.pdf'); plt.savefig('Lorenz_curve_revised.png', dpi=110)
sc = np.sign(d0[1:-1]); print('sign changes', int((np.diff(sc[sc != 0]) != 0).sum()), 'band excl 0 frac', float(((lo > 0) | (hi < 0))[1:-1].mean()))
print('at u=.5', {k: round(float(lc(g)[0][100]), 3) for k, g in G.items()})
