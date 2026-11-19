import numpy as np
from stiefel import *
rng = np.random.default_rng(21)
n, p = 6, 3
# (a) géodésique canonique sous forme d'une seule exponentielle n x n : Y(t) = expm(t(G S^T - S G^T)) S, G=(I-SS^T/2)D
S = rand_stiefel(n, p, rng); D = rand_tangent(S, rng, 1.0)
G = D - 0.5 * S @ (S.T @ D); W = G @ S.T - S @ G.T
print("(a) |expm(W)S - Exp_c(S,D)| =", np.linalg.norm(expm(W) @ S - exp_c(S, D)))
# draft: Xi = D S^T - S D^T + 2 S D^T S S^T, Omega = S^T D ; Y = e^{Xi} S e^{Omega}
Xi = D @ S.T - S @ D.T + 2 * S @ D.T @ S @ S.T; Om = S.T @ D
print("    draft e^{Xi} S e^{Om} vs Exp_c :", np.linalg.norm(expm(Xi) @ S @ expm(Om) - exp_c(S, D)),
      "| Xi S Om =", np.linalg.norm(Xi @ S @ Om), "(=0 ssi géodésique)")
# (b) gradient de F(S) = 1/2 sum w_l Lq(S,S_l)^2 : différences finies vs formules
Ss = [exp_c(S, rand_tangent(S, rng, 0.6)) for _ in range(4)]; w = np.ones(4) / 4
def F(X): return 0.5 * sum(wl * quasi_geodesic(X, Sl)[1]["length"]**2 for wl, Sl in zip(w, Ss))
def Fd(X): return 0.5 * sum(wl * dist_c(X, Sl)[0]**2 for wl, Sl in zip(w, Ss))
X = exp_c(S, rand_tangent(S, rng, 0.2))
g_draft = np.zeros_like(X); g_vel = np.zeros_like(X); g_log = np.zeros_like(X)
I = np.eye(n)
for wl, Sl in zip(w, Ss):
    Xi_l = 0.5 * np.real(logm((I - 2*Sl@Sl.T) @ (I - 2*X@X.T))); Om_l = np.real(logm(X.T @ expm(-Xi_l) @ Sl))
    g_draft += wl * Xi_l @ X @ Om_l
    g_vel += -wl * (Xi_l @ X + X @ Om_l)
    g_log += -wl * log_c_sylv(X, Sl)[0]
# gradient riemannien canonique par différences finies : dF(X)[V] = <grad, V>_c
def fd_dir(fun, V, h=1e-6): return (fun(polar(X + h*V)[0]) - fun(polar(X - h*V)[0])) / (2*h)
Vs = [rand_tangent(X, rng, 1.0) for _ in range(5)]
print("(b) dérivée directionnelle de F_quasi (diff. finies) vs <g,V>_c pour g = draft / -(XiS+SOm) / -Log")
for V in Vs:
    print(f"    FD={fd_dir(F, V):+.6f}  draft={inner_c(X, g_draft, V):+.6f}  vitesse={inner_c(X, g_vel, V):+.6f}  | F_dist: FD={fd_dir(Fd, V):+.6f}  -Log={inner_c(X, g_log, V):+.6f}")
