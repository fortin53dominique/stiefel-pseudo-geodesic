import numpy as np
from stiefel import *
from exp_dc import dc_nodes, kink

def quasi_exp_vel(U, D, t=1.0):
    A = skew(U.T @ D); Q, s, Vt = svd(D - U @ (U.T @ D), full_matrices=False); V = Vt.T
    eA = expm(t*A)
    G = (U @ V * np.cos(t*s) + Q * np.sin(t*s)) @ V.T
    dG = (-U @ V * (np.sin(t*s)*s) + Q * (np.cos(t*s)*s)) @ V.T
    Y = G @ eA
    return Y, dG @ eA + Y @ A

def traj(X0, K, ell, theta, kind, rng):
    P = [X0]; D = rand_tangent(X0, rng, ell)
    for _ in range(K):
        Y, V = exp_c(P[-1], D, with_velocity=True) if kind == "geo" else quasi_exp_vel(P[-1], D)
        Y = polar(Y)[0]; P.append(Y)
        V = proj_tangent(Y, V); u = V / norm_c(Y, V)
        xi = proj_tangent(Y, rng.standard_normal(Y.shape)); xi -= inner_c(Y, xi, u) * u; xi /= norm_c(Y, xi)
        D = ell * (np.cos(theta) * u + np.sin(theta) * xi)
    return P

def plen(N, mode="geo"):
    if mode == "geo":
        return sum(dist_c(a, b)[0] for a, b in zip(N[:-1], N[1:]))
    return sum(quasi_geodesic(a, b)[1]["length"] for a, b in zip(N[:-1], N[1:]))

if __name__ == "__main__":
    # vérif vitesse analytique quasi
    rng = np.random.default_rng(0)
    U = rand_stiefel(6,3,rng); D = rand_tangent(U, rng, 0.7); h=1e-6
    Y, V = quasi_exp_vel(U, D, 0.8); Vfd = (quasi_exp(U, D, 0.8+h)-quasi_exp(U, D, 0.8-h))/(2*h)
    print("vérif vitesse quasi (diff. finies):", np.linalg.norm(V-Vfd), " vitesse canon", norm_c(Y,V), "attendu 0.7")

    rng = np.random.default_rng(7)
    for kind in ["geo", "quasi"]:
        for (K, ell, th) in [(4, 0.3, 0.0), (8, 0.2, 0.5), (8, 0.25, 1.0), (16, 0.15, 0.6)]:
            P = traj(rand_stiefel(6, 3, rng), K, ell, th, kind, rng)
            dE = dist_c(P[0], P[-1])[0]
            # longueur "vraie" des morceaux : distance entre points d'inflexion consécutifs
            dpieces = plen(P)
            print(f"[{kind}] K={K} ell={ell} th={th}: L_traj={K*ell:.4f}  somme d(P_k,P_k+1)={dpieces:.4f}  d(P0,PK)={dE:.4f}")
            for depth in [0, 1, 2, 3, 4, 6]:
                m = 2**depth
                N = dc_nodes(P[0], P[-1], depth)
                try: Lq = plen(N, "quasi")
                except ValueError: Lq = float("nan")
                Lgd = plen(P[::K//m]) if m <= K else float("nan")
                print(f"   m={m:2d}  L_DC_geo={plen(N):.4f}  L_DC_quasi={Lq:.4f}  L_guidee={Lgd:.4f}")
