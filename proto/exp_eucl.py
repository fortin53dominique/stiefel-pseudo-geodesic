"""Projet en métrique euclidienne : D&C, trajectoires, Karcher, portée du log."""
import numpy as np
from stiefel import *
from exp_dc import dc_nodes

def plen_e(N): return sum(dist_e(a, b)[0] for a, b in zip(N[:-1], N[1:]))
def rand_tan_e(X, rng, r):
    D = proj_tangent(X, rng.standard_normal(X.shape)); return r * D / np.linalg.norm(D)
rng = np.random.default_rng(41)
n, p = 6, 3

print("=== A. D&C entre X et Y=Exp^e(Δ) : excès relatif L_D&C/d_e - 1 et écart des noeuds à la géodésique euclidienne")
for h in [0.5, 1.0, 2.0, 3.0]:
    X = rand_stiefel(n, p, rng); D = rand_tan_e(X, rng, h); Y = exp_e(X, D)
    out = []
    for depth in [1, 2, 3, 5]:
        m = 2**depth; N = dc_nodes(X, Y, depth)
        err = max(np.linalg.norm(N[j] - exp_e(X, D, j/m)) for j in range(m+1))
        out.append(f"m={m}: {plen_e(N)/h-1:+.1e} / {err:.1e}")
    print(f"h={h}: " + " | ".join(out))

print("\n=== B. Trajectoires (morceaux géodésiques euclidiens, longueur ell, cassure theta)")
def traj_e(X0, K, ell, th):
    P = [X0]; D = rand_tan_e(X0, rng, ell)
    for _ in range(K):
        S = P[-1]; hh = 1e-6
        Y = exp_e(S, D); V = (exp_e(S, D, 1+hh) - exp_e(S, D, 1-hh)) / (2*hh)
        Y = polar(Y)[0]; P.append(Y); V = proj_tangent(Y, V); u = V/np.linalg.norm(V)
        xi = proj_tangent(Y, rng.standard_normal(Y.shape)); xi -= np.sum(xi*u)*u; xi /= np.linalg.norm(xi)
        D = ell*(np.cos(th)*u + np.sin(th)*xi)
    return P
for (K, ell, th) in [(8, 0.25, 0.0), (8, 0.25, 1.0), (16, 0.15, 0.6)]:
    P = traj_e(rand_stiefel(n, p, rng), K, ell, th)
    dE = dist_e(P[0], P[-1])[0]
    row = [f"m={2**d}: {plen_e(dc_nodes(P[0], P[-1], d)):.4f}" for d in [0, 2, 4]]
    gd = [f"m={m}: {plen_e(P[::K//m]):.4f}" for m in [2, 4, K]]
    print(f"K={K} ell={ell} th={th}: L_traj={K*ell:.4f} somme d_e(P_k,P_k+1)={plen_e(P):.4f} d_e(P0,PK)={dE:.4f} | D&C {' '.join(row)} | guidée {' '.join(gd)}")

print("\n=== C. Moyenne de Karcher euclidienne vs moyenne projetée (Bouchard) et arbre de milieux projetés, St(10,4), N=16")
def karcher_e(Ss, X0, tol=1e-10):
    X = X0
    for k in range(100):
        g = sum(log_e(X, S)[0] for S in Ss) / len(Ss)
        if np.linalg.norm(g) < tol: return X, k
        X = exp_e(X, g)
    return X, 100
def tree(L):
    L = list(L)
    while len(L) > 1: L = [polar((L[i]+L[i+1])/2)[0] for i in range(0, len(L), 2)]
    return L[0]
for sigma in [0.2, 0.5, 0.8, 1.1]:
    res = []
    for t in range(4):
        C = rand_stiefel(10, 4, rng)
        Ss = [exp_e(C, rand_tan_e(C, rng, sigma*abs(rng.standard_normal())+1e-3)) for _ in range(16)]
        Pm = polar(sum(Ss)/16)[0]; K, it = karcher_e(Ss, Pm)
        res.append((it, dist_e(K, Pm)[0], dist_e(K, tree(Ss))[0]))
    r = np.median(np.array(res), axis=0)
    print(f"sigma={sigma}: itér {r[0]:.0f} | d_e(projetée, Karcher)={r[1]:.1e} | d_e(arbre polaire, Karcher)={r[2]:.1e}")

print("\n=== D. Portée du log euclidien (St(6,3)), 10 tirages")
for r in [3.5, 4.0, 5.0]:
    ok = 0; short = 0
    for _ in range(10):
        X = rand_stiefel(n, p, rng); D = rand_tan_e(X, rng, r); Y = exp_e(X, D)
        D1, k, c = log_e(X, Y)
        if c and np.linalg.norm(exp_e(X, D1) - Y) < 1e-9:
            ok += 1; short += np.linalg.norm(D1) < r - 1e-6
    print(f"|Δ|={r}: log convergé {ok}/10, dont {short} vers une géodésique plus courte que Δ")
