import numpy as np
from stiefel import *
rng = np.random.default_rng(6)
print("St(n,p) | d_c | échec det(R)=-1 | L_quasi/d_c médian [min,max] | ||BA|| médian")
for (n, p) in [(6, 3), (10, 4), (20, 5)]:
    for r in [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]:
        fails, ratios, accs = 0, [], []
        for _ in range(40):
            X = rand_stiefel(n, p, rng); Y = exp_c(X, rand_tangent(X, rng, r))
            try:
                _, info = quasi_geodesic(X, Y)
            except ValueError:
                fails += 1; continue
            ratios.append(info['length'] / r); accs.append(info['acc'])
        rs = f"{np.median(ratios):.4f} [{min(ratios):.4f},{max(ratios):.4f}]" if ratios else "-"
        print(f"St({n},{p}) r={r}: échecs {fails}/40 | {rs} | {np.median(accs) if accs else float('nan'):.3f}")
for r in [1.0, 2.0, 2.5]:
    it0, it1, e1 = [], [], []
    for _ in range(10):
        X = rand_stiefel(6, 3, rng); D = rand_tangent(X, rng, r); Y = exp_c(X, D)
        it0.append(log_c(X, Y)[1]); D1, k1, _ = log_c_sylv(X, Y); it1.append(k1); e1.append(np.linalg.norm(D1-D))
    print(f"log r={r}: itérations Zimmermann {np.median(it0)} -> Sylvester {np.median(it1)}, erreur max {max(e1):.1e}")
