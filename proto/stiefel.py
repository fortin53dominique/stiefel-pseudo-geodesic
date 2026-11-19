"""Prototype Python (miroir du module Julia StiefelGeo) : géométrie de St(n,p).

Métrique canonique  g_X(D,D) = tr(D^T (I - X X^T/2) D)   (Edelman-Arias-Smith 1998)
Exp canonique       : EAS 1998, éq. (2.42)
Log canonique       : Zimmermann 2017 (itération sur le bloc C), avec prétraitement de Procrustes
Exp euclidienne     : EAS 1998, éq. (2.41)
Projection          : facteur polaire (point le plus proche en norme de Frobenius)
"""
import numpy as np
from scipy.linalg import expm, logm, qr, svd

def sym(A): return 0.5 * (A + A.T)
def skew(A): return 0.5 * (A - A.T)

def rand_stiefel(n, p, rng):
    Q, R = np.linalg.qr(rng.standard_normal((n, p)))
    return Q * np.sign(np.diag(R))

def proj_tangent(X, Z):
    return Z - X @ sym(X.T @ Z)

def inner_c(X, D1, D2):
    return np.trace(D1.T @ D2) - 0.5 * np.trace((X.T @ D1).T @ (X.T @ D2))

def norm_c(X, D):
    return np.sqrt(max(inner_c(X, D, D), 0.0))

def polar(Z):
    U, s, Vt = svd(Z, full_matrices=False)
    return U @ Vt, s

def _exp_c_parts(X, D):
    n, p = X.shape
    A = skew(X.T @ D)
    Q, R = qr(D - X @ (X.T @ D), mode="economic")
    M = np.block([[A, -R.T], [R, np.zeros((p, p))]])
    return Q, M

def exp_c(X, D, t=1.0, with_velocity=False):
    p = X.shape[1]
    Q, M = _exp_c_parts(X, D)
    E = expm(t * M)
    Y = X @ E[:p, :p] + Q @ E[p:, :p]
    if not with_velocity:
        return Y
    EM = E @ M
    V = X @ EM[:p, :p] + Q @ EM[p:, :p]
    return Y, V

def exp_e(X, D, t=1.0):
    p = X.shape[1]
    A = X.T @ D
    S = D.T @ D
    M = np.block([[A, -S], [np.eye(p), A]])
    E = expm(t * M)
    XD = np.hstack([X, D])
    return XD @ E[:, :p] @ expm(-t * A)

def log_c(X, Y, tol=1e-12, maxit=200):
    """Log canonique de Zimmermann (2017). Retourne (Delta, iterations, converged)."""
    n, p = X.shape
    M = X.T @ Y
    Q, N = qr(Y - X @ M, mode="economic")
    W = np.vstack([M, N])
    Qf, _ = qr(W)                       # 2p x 2p complet
    V = np.hstack([W, Qf[:, p:]])
    # Procrustes : rend le bloc inférieur droit symétrique semi-défini positif
    U, s, Vt = svd(V[p:, p:])
    V[:, p:] = V[:, p:] @ (Vt.T @ U.T)
    if np.linalg.det(V) < 0:
        V[:, -1] *= -1
    conv = False
    for k in range(maxit):
        L = logm(V)
        L = skew(np.real(L))
        C = L[p:, p:]
        if np.linalg.norm(C) < tol:
            conv = True
            break
        V[:, p:] = V[:, p:] @ expm(-C)
    D = X @ L[:p, :p] + Q @ L[p:, :p]
    return D, k, conv

def dist_c(X, Y):
    D, k, conv = log_c(X, Y)
    return norm_c(X, D), conv

def rand_tangent(X, rng, length=1.0):
    D = proj_tangent(X, rng.standard_normal(X.shape))
    return length * D / norm_c(X, D)

# ---------------- Quasi-géodésiques (Silva Leite et al. ; forme économique Bendokat-Zimmermann 2021)
from scipy.linalg import solve_sylvester

def grassmann_log(U, Ut):
    """Log de Grassmann (représentants Stiefel) : renvoie Q, Theta (diag), V avec
    (I-UU^T) Ut (U^T Ut)^{-1} = Q tan(Theta) V^T."""
    M = U.T @ Ut
    K = (Ut - U @ M) @ np.linalg.inv(M)
    Q, s, Vt = svd(K, full_matrices=False)
    return Q, np.arctan(s), Vt.T

def quasi_geodesic(U, Ut):
    """Quasi-géodésique gamma(t) = (U V cos(tΘ) + Q sin(tΘ)) V^T expm(tA), gamma(0)=U, gamma(1)=Ut.
    Retourne une fonction t->gamma(t), et (A, B=ΘV^T dans la base Q, vitesse, ||BA|| accel. covariante)."""
    Q, th, V = grassmann_log(U, Ut)
    G1 = (U @ V * np.cos(th) + Q * np.sin(th)) @ V.T
    R = Ut.T @ G1                      # G1 = Ut R, R in O(p)
    if np.linalg.det(R) < 0:
        raise ValueError("det R = -1 : pas de logarithme réel (quasi-géodésique indéfinie)")
    A = skew(np.real(logm(R.T)))
    B = (th[:, None] * V.T)            # coefficients de U_perp B dans la base Q : Q B
    speed = np.sqrt(0.5 * np.sum(A**2) + np.sum(B**2))
    acc = np.linalg.norm(B @ A)
    def gamma(t):
        return (U @ V * np.cos(t * th) + Q * np.sin(t * th)) @ V.T @ expm(t * A)
    def velocity0():
        return U @ A + Q @ B
    return gamma, dict(A=A, B=B, Q=Q, length=speed, acc=acc, delta0=velocity0())

def quasi_exp(U, D, t=1.0):
    """Retraction RS de Bendokat-Zimmermann : quasi-géodésique issue de U de vitesse D."""
    A = skew(U.T @ D)
    Q, s, Vt = svd(D - U @ (U.T @ D), full_matrices=False)
    V = Vt.T
    return (U @ V * np.cos(t * s) + Q * np.sin(t * s)) @ V.T @ expm(t * A)

def log_c_sylv(X, Y, tol=1e-12, maxit=200):
    """Log canonique de Zimmermann-Hüper (Alg. 4, variante Sylvester)."""
    n, p = X.shape
    M = X.T @ Y
    Q, N = qr(Y - X @ M, mode="economic")
    W = np.vstack([M, N])
    Qf, _ = qr(W)
    V = np.hstack([W, Qf[:, p:]])
    U_, s, Vt = svd(V[p:, p:]); V[:, p:] = V[:, p:] @ (Vt.T @ U_.T)
    if np.linalg.det(V) < 0: V[:, -1] *= -1
    conv = False
    for k in range(maxit):
        L = skew(np.real(logm(V)))
        Bk, C = L[p:, :p], L[p:, p:]
        if np.linalg.norm(C) < tol:
            conv = True; break
        S = Bk @ Bk.T / 12 - 0.5 * np.eye(p)
        G = solve_sylvester(S, S, C)
        V[:, p:] = V[:, p:] @ expm(G)
    return X @ L[:p, :p] + Q @ L[p:, :p], k, conv

# ---------------- Métrique euclidienne (induite) : log par tir (Gauss-Newton dans une base de T_X)
def tangent_basis_e(X):
    """Base orthonormée (produit de Frobenius) de T_X St : X(E_ij-E_ji)/sqrt2, X_perp e_k e_j^T."""
    n, p = X.shape
    Qf, _ = qr(X)                      # complet n x n
    Xp = Qf[:, p:]
    B = []
    for i in range(p):
        for j in range(i + 1, p):
            E = np.zeros((p, p)); E[i, j] = 1; E[j, i] = -1
            B.append(X @ E / np.sqrt(2))
    for k in range(n - p):
        for j in range(p):
            E = np.zeros((n - p, p)); E[k, j] = 1
            B.append(Xp @ E)
    return B

def log_e(X, Y, D0=None, tol=1e-12, maxit=50, h=1e-7):
    """Log riemannien pour la métrique euclidienne : résout Exp^e_X(Δ) = Y par Gauss-Newton.
    Retourne (Δ, itérations, convergé)."""
    Bs = tangent_basis_e(X)
    M = np.array([b.ravel() for b in Bs])            # d x np
    D = proj_tangent(X, Y - X) if D0 is None else D0
    c = M @ D.ravel()
    for k in range(maxit):
        D = (M.T @ c).reshape(X.shape)
        r = (exp_e(X, D) - Y).ravel()
        if np.linalg.norm(r) < tol:
            return D, k, True
        J = np.empty((r.size, len(c)))
        for i, b in enumerate(Bs):
            J[:, i] = ((exp_e(X, D + h * b) - exp_e(X, D - h * b)) / (2 * h)).ravel()
        dc, *_ = np.linalg.lstsq(J, -r, rcond=None)
        c = c + dc
    D = (M.T @ c).reshape(X.shape)
    return D, maxit, False

def dist_e(X, Y, **kw):
    D, _, ok = log_e(X, Y, **kw)
    return np.linalg.norm(D), ok
