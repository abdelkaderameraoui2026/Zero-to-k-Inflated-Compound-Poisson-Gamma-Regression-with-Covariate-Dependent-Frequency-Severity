"""Section 6.1: currency invariance of the scale-equivariant Laplace statistics (xi* = Sbar).
8 samples of the main design without inflation (S0, m=1000); each is refitted under H0 after S -> cS."""
import numpy as np, warnings
warnings.filterwarnings('ignore')
from core import SchemeB, gen_data, laplace_stats
G = np.array([0.2, 0.5, -0.3]); B = np.array([1.0, 0.4, -0.2]); NU = 2.5; K = 2
worst = 0.0
for r in range(8):
    rng = np.random.default_rng([20261219, 99, r])
    X, S, N = gen_data(rng, 1000, G, B, NU, np.zeros(K + 1))
    ref = None
    for c in (1.0, 0.01, 1000.0):
        mdl = SchemeB(X, c * S, K, 20)
        th0, ll0, _ = mdl.fit(free_w=False)
        st = np.array(laplace_stats(X, c * S, th0))
        if ref is None: ref = st
        else:
            rel = np.abs(st / ref - 1).max(); worst = max(worst, rel)
            print(f'sample {r} c={c:g}: S={st[0]:.6g} T={st[1]:.6g}  max relative change {rel:.2e}')
print(f'largest relative change over 8 samples: {worst:.2e}')
