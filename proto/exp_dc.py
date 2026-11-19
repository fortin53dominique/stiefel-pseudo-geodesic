"""E3/E4 : divide & conquer par milieux projetés ; trajectoires géodésiques par morceaux."""
import numpy as np
from stiefel import *

def dc_nodes(A, B, depth):
    """Noeuds dyadiques obtenus par milieux projetés récursifs (2^depth morceaux)."""
    if depth == 0:
        return [A, B]
    M, s = polar((A + B) / 2)
    if s.min() < 1e-8:
        raise ValueError("milieu arithmétique de rang déficient")
    left = dc_nodes(A, M, depth - 1)
    right = dc_nodes(M, B, depth - 1)
    return left + right[1:]

def lengths(nodes):
    Lc, Lchord, ok = 0.0, 0.0, True
    for a, b in zip(nodes[:-1], nodes[1:]):
        d, conv = dist_c(a, b); ok &= conv
        Lc += d; Lchord += np.linalg.norm(b - a)
    return Lc, Lchord, ok

def kink(X, U, V):
    """écart à pi de l'angle entre deux directions log en X (0 = pas de cassure)."""
    c = inner_c(X, U, V) / (norm_c(X, U) * norm_c(X, V))
    return np.pi - np.arccos(np.clip(c, -1, 1))

def broken_geodesic(X0, K, ell, theta, rng):
    """K morceaux de géodésique canonique de longueur ell ; à chaque jonction la direction
    tourne d'un angle theta (dans une direction tangente aléatoire) : continuité C0,
    cassure contrôlée."""
    P = [X0]
    D = rand_tangent(X0, rng, ell)
    for k in range(K):
        Y, V = exp_c(P[-1], D, with_velocity=True)
        P.append(Y)
        u = V / norm_c(Y, V)
        xi = proj_tangent(Y, rng.standard_normal(Y.shape))
        xi = xi - inner_c(Y, xi, u) * u
        xi = xi / norm_c(Y, xi)
        D = ell * (np.cos(theta) * u + np.sin(theta) * xi)
    return P

if __name__ == "__main__":
    rng = np.random.default_rng(2)
    n, p = 6, 3

    print("=== A. Convergence des noeuds D&C vers une géodésique (St(6,3)), erreur max sur les noeuds")
    for h in [0.5, 1.0, 2.0]:
        X = rand_stiefel(n, p, rng); D = rand_tangent(X, rng, h)
        Yc, Ye = exp_c(X, D), exp_e(X, D)
        dE = np.linalg.norm(exp_e(X, D, 0.5) - exp_c(X, D, 0.5))
        print(f"h={h}: écart entre milieux canonique et euclidien = {dE:.2e}")
        for depth in range(1, 8):
            m = 2 ** depth
            Nc = dc_nodes(X, Yc, depth); Ne = dc_nodes(X, Ye, depth)
            errc = max(np.linalg.norm(Nc[j] - exp_c(X, D, j / m)) for j in range(m + 1))
            erre = max(np.linalg.norm(Ne[j] - exp_e(X, D, j / m)) for j in range(m + 1))
            Lc, _, _ = lengths(Nc)
            print(f"  depth={depth} ({m:3d} morceaux): vs géod. canon {errc:.2e} | vs géod. eucl {erre:.2e} | L_c(D&C)={Lc:.6f} (d_c={h})")

    print("\n=== B. Trajectoires brisées vs reconstruction D&C depuis les extrémités (St(6,3))")
    print("K, ell, theta | L_traj | d_c(P0,PK) | L_c(D&C) pour 1,2,4,...,64 morceaux | cassure max D&C (deg)")
    for (K, ell, theta) in [(4, 0.3, 0.0), (4, 0.3, 0.3), (8, 0.2, 0.5), (8, 0.25, 1.0), (16, 0.15, 0.6), (8, 0.4, 1.2)]:
        X0 = rand_stiefel(n, p, rng)
        P = broken_geodesic(X0, K, ell, theta, rng)
        Ltraj = sum(dist_c(a, b)[0] for a, b in zip(P[:-1], P[1:]))
        dPK, conv = dist_c(P[0], P[-1])
        row = []
        maxk = 0
        for depth in range(0, 7):
            N = dc_nodes(P[0], P[-1], depth)
            row.append(lengths(N)[0])
        N = dc_nodes(P[0], P[-1], 3)
        for j in range(1, len(N) - 1):
            maxk = max(maxk, kink(N[j], log_c(N[j], N[j-1])[0], log_c(N[j], N[j+1])[0]))
        # cassures réelles de la trajectoire
        tk = max(kink(P[j], log_c(P[j], P[j-1])[0], log_c(P[j], P[j+1])[0]) for j in range(1, K))
        print(f"K={K:2d} ell={ell} th={theta}: L_traj={Ltraj:.4f} (Kl={K*ell:.2f}, cassure max {np.degrees(tk):.1f}°) "
              f"d_c={dPK:.4f}{'' if conv else '(!)'} | " + " ".join(f"{x:.4f}" for x in row) + f" | {np.degrees(maxk):.2f}°")

    print("\n=== C. D&C guidé par la trajectoire : chaque morceau [P_i,P_i+1] reconstruit, longueur vs ell")
    X0 = rand_stiefel(n, p, rng)
    P = broken_geodesic(X0, 6, 0.4, 0.8, rng)
    for depth in [0, 1, 2, 4, 6]:
        Ls = [lengths(dc_nodes(a, b, depth))[0] for a, b in zip(P[:-1], P[1:])]
        print(f"depth={depth}: somme={sum(Ls):.8f} (vraie {6*0.4:.8f}), excès relatif max par morceau {max(L/0.4-1 for L in Ls):.2e}")

    print("\n=== D. Milieu projeté de deux noeuds non consécutifs vs point de la trajectoire")
    P = broken_geodesic(X0, 8, 0.25, 0.0, rng)  # theta=0 : vraie géodésique
    for (i, j) in [(0, 2), (0, 4), (0, 8), (2, 6)]:
        M = polar((P[i] + P[j]) / 2)[0]
        print(f"theta=0, ({i},{j}) : d_c(P_mid, P[{(i+j)//2}]) = {dist_c(M, P[(i+j)//2])[0]:.2e}")
    P = broken_geodesic(X0, 8, 0.25, 0.7, rng)
    for (i, j) in [(0, 2), (0, 4), (0, 8), (2, 6)]:
        M = polar((P[i] + P[j]) / 2)[0]
        print(f"theta=0.7, ({i},{j}) : d_c(P_mid, P[{(i+j)//2}]) = {dist_c(M, P[(i+j)//2])[0]:.2e}")
