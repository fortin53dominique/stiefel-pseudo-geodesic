"""Moyenne de Karcher sur St(n,p) (métrique canonique) vs moyennes 'divide & conquer' et projetée."""
import numpy as np
from stiefel import *
def karcher(Ss, X0, tol=1e-10, maxit=200):
    X = X0; nlog = 0
    for k in range(maxit):
        g = sum(log_c_sylv(X, S)[0] for S in Ss) / len(Ss); nlog += len(Ss)
        if np.sqrt(inner_c(X, g, g)) < tol: return X, k, nlog
        X = exp_c(X, g)
    return X, maxit, nlog
def tree(Ss, mid):
    L = list(Ss)
    while len(L) > 1:
        L = [mid(L[i], L[i+1]) for i in range(0, len(L), 2)]
    return L[0]
mid_polar = lambda A, B: polar((A + B) / 2)[0]
mid_exact = lambda A, B: exp_c(A, 0.5 * log_c_sylv(A, B)[0])
def inductive(Ss):
    M = Ss[0]
    for k, S in enumerate(Ss[1:], start=2):
        M = exp_c(M, log_c_sylv(M, S)[0] / k)
    return M
rng = np.random.default_rng(30)
n, p, N = 10, 4, 16
print("sigma | itér. Karcher | d(.,Karcher) : projetée (Bouchard) | arbre milieux projetés | arbre milieux exacts | inductive (Sturm)")
for sigma in [0.2, 0.5, 0.8, 1.1]:
    res = []
    for trial in range(5):
        C = rand_stiefel(n, p, rng)
        Ss = [exp_c(C, rand_tangent(C, rng, sigma * abs(rng.standard_normal()) + 1e-3)) for _ in range(N)]
        Pm = polar(sum(Ss) / N)[0]
        K, it, nlog = karcher(Ss, Pm)
        res.append((it, dist_c(K, Pm)[0], dist_c(K, tree(Ss, mid_polar))[0], dist_c(K, tree(Ss, mid_exact))[0], dist_c(K, inductive(Ss))[0]))
    r = np.median(np.array(res), axis=0)
    print(f"{sigma:4.1f} | {r[0]:4.0f} | {r[1]:.2e} | {r[2]:.2e} | {r[3]:.2e} | {r[4]:.2e}")
