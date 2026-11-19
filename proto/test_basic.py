import numpy as np
from stiefel import *

rng = np.random.default_rng(0)
for (n, p) in [(6, 3), (10, 4), (5, 1), (4, 4), (20, 5)]:
    print(f"--- St({n},{p})")
    for r in [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        errs, its, fails, feas = [], [], 0, []
        for _ in range(20):
            X = rand_stiefel(n, p, rng)
            D = rand_tangent(X, rng, r)
            Y = exp_c(X, D)
            feas.append(np.linalg.norm(Y.T @ Y - np.eye(p)))
            D2, k, conv = log_c(X, Y)
            if not conv: fails += 1
            errs.append(np.linalg.norm(D2 - D)); its.append(k)
        print(f"r={r:4.1f} |YtY-I|max={max(feas):.1e}  |Log(Exp D)-D| med={np.median(errs):.1e} max={max(errs):.1e} it_med={np.median(its):.0f} non-conv={fails}/20")
