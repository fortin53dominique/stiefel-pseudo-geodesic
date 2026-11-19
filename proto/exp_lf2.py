import numpy as np
from stiefel import *
from exp_dc import dc_nodes
def mid_c(A, B): return exp_c(A, 0.5 * log_c_sylv(A, B)[0])
def leapfrog(N, maxsweep=600, tol=1e-10):
    N = [x.copy() for x in N]
    for s in range(1, maxsweep+1):
        mv = 0
        for par in (1, 2):
            for j in range(par, len(N)-1, 2):
                new = mid_c(N[j-1], N[j+1]); mv = max(mv, np.linalg.norm(new-N[j])); N[j] = new
        if mv < tol: return N, s
    return N, maxsweep
rng = np.random.default_rng(3)
for r in [2.0, 2.8, 3.0, 3.3]:
    for trial in range(3):
        X = rand_stiefel(6, 3, rng); D = rand_tangent(X, rng, r); Y = exp_c(X, D)
        Dd, _, ok = log_c_sylv(X, Y)
        N, s = leapfrog(dc_nodes(X, Y, 2))
        Dl = 4 * log_c_sylv(X, N[1])[0]
        L = sum(dist_c(a, b)[0] for a, b in zip(N[:-1], N[1:]))
        print(f"d={r} essai {trial}: log direct {'OK' if ok and np.linalg.norm(Dd-D)<1e-8 else 'KO'} | leapfrog {s} balayages, |Dl-D|={np.linalg.norm(Dl-D):.1e}, L={L:.6f}, |Exp(Dl)-Y|={np.linalg.norm(exp_c(X,Dl)-Y):.1e}", flush=True)
