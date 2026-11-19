import numpy as np
from stiefel import *
rng = np.random.default_rng(40)
for (n, p) in [(6, 3), (10, 4)]:
    for r in [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        err, its, fail = [], [], 0
        for _ in range(10):
            X = rand_stiefel(n, p, rng); D = proj_tangent(X, rng.standard_normal((n, p))); D *= r / np.linalg.norm(D)
            Y = exp_e(X, D)
            D1, k, ok = log_e(X, Y)
            if not ok or np.linalg.norm(D1 - D) > 1e-6: fail += 1
            else: err.append(np.linalg.norm(D1 - D)); its.append(k)
        print(f"St({n},{p}) |Δ|_F={r}: échecs {fail}/10  erreur méd {np.median(err) if err else float('nan'):.1e}  itér {np.median(its) if its else float('nan')}")
