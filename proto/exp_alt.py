"""Trajectoires 'à la Krakowski-Silva Leite' : alternance de morceaux géodésiques horizontaux
(Grassmann, S^T D = 0) et verticaux (S Omega). Comparaison L_traj, d, quasi-géodésique, D&C."""
import numpy as np
from stiefel import *
from exp_dc import dc_nodes
from exp_e5 import plen

def alt_traj(X0, K, ell, rng):
    P = [X0]
    for k in range(K):
        S = P[-1]
        if k % 2 == 0:   # horizontal
            D = rng.standard_normal(S.shape); D = D - S @ (S.T @ D)
        else:            # vertical
            D = S @ skew(rng.standard_normal((S.shape[1],)*2))
        D = ell * D / norm_c(S, D)
        P.append(polar(exp_c(S, D))[0])
    return P

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    # 1) brisée en 2 morceaux de Krakowski : d <= L_quasi <= L_broken
    print("Paire (S1,S2) : d_c, L_quasi = sqrt(h^2+v^2), L_brisée = h+v")
    for r in [0.3, 0.8, 1.5]:
        X = rand_stiefel(6, 3, rng); Y = exp_c(X, rand_tangent(X, rng, r))
        _, info = quasi_geodesic(X, Y)
        h = np.linalg.norm(info["B"]); v = np.linalg.norm(info["A"]) / np.sqrt(2)
        print(f"  d={dist_c(X,Y)[0]:.4f}  L_quasi={info['length']:.4f}  L_brisée={h+v:.4f}  (h={h:.3f}, v={v:.3f})")
    # 2) trajectoires alternées
    for (K, ell) in [(4, 0.3), (8, 0.25), (16, 0.15)]:
        P = alt_traj(rand_stiefel(6, 3, rng), K, ell, rng)
        d = dist_c(P[0], P[-1])[0]
        _, qi = quasi_geodesic(P[0], P[-1])
        print(f"[alt] K={K} ell={ell}: L_traj={K*ell:.4f}  d(P0,PK)={d:.4f}  L_quasi(P0,PK)={qi['length']:.4f}")
        for depth in [0, 1, 2, 3, 5]:
            m = 2**depth
            N = dc_nodes(P[0], P[-1], depth)
            Lgd = plen(P[::K//m]) if m <= K else float("nan")
            print(f"   m={m:2d}  L_DC_geo={plen(N):.4f}  L_DC_quasi={plen(N,'quasi'):.4f}  L_guidee={Lgd:.4f}")
