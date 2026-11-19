"""
    MoyennesGeo

Géométrie de SPD(n) (métrique affine-invariante du draft, ⟨Δ₁,Δ₂⟩_P = ⟨P⁻¹Δ₁, P⁻¹Δ₂⟩_F)
et de L⁺(n), matrices triangulaires inférieures à diagonale positive (métrique log-Cholesky,
Lin 2019), avec les moyennes pondérées euclidienne et riemannienne de chaque variété.

Notations : ⌊L⌋ partie strictement triangulaire inférieure, 𝔻(L) diagonale.
"""
module MoyennesGeo

using LinearAlgebra, Random

export dirichlet, randspd, randtangent_spd, exp_spd, log_spd, dist_spd, mean_euclid_spd, karcher_spd,
       harmonic_spd, loewner_ge, exp_chol, dist_chol, randtangent_chol, mean_euclid_chol, mean_logchol,
       objective

symm(A) = (A + A') / 2

"Poids aléatoires d'une combinaison convexe (Dirichlet(1,…,1))."
dirichlet(N; rng = Random.default_rng()) = (e = -log.(rand(rng, N)); e / sum(e))

# ------------------------------------------------------------------ SPD(n), métrique affine-invariante
"f(P) = V f(Λ) Vᵀ pour P symétrique."
function spdfun(f, P)
    F = eigen(Symmetric(symm(P)))
    return symm(F.vectors * Diagonal(f.(F.values)) * F.vectors')
end

"Matrice SPD aléatoire de valeurs propres exp(c ξ_i), ξ_i ~ N(0,1), vecteurs propres uniformes."
function randspd(n; c = 1.0, rng = Random.default_rng())
    Q = Matrix(qr(randn(rng, n, n)).Q)
    return symm(Q * Diagonal(exp.(c * randn(rng, n))) * Q')
end

"Vecteur tangent en P de longueur affine-invariante `len` : V = P^½ W P^½, ‖W‖_F = len."
function randtangent_spd(P; len = 1.0, rng = Random.default_rng())
    W = symm(randn(rng, size(P)...)); W *= len / norm(W)
    R = spdfun(sqrt, P)
    return symm(R * W * R)
end

"Exp_P(V) = P^½ exp(P^-½ V P^-½) P^½."
function exp_spd(P, V)
    R = spdfun(sqrt, P); Ri = spdfun(x -> 1 / sqrt(x), P)
    return symm(R * spdfun(exp, Ri * V * Ri) * R)
end

"Log_P(Q) = P^½ log(P^-½ Q P^-½) P^½."
function log_spd(P, Q)
    R = spdfun(sqrt, P); Ri = spdfun(x -> 1 / sqrt(x), P)
    return symm(R * spdfun(log, Ri * Q * Ri) * R)
end

"d(P,Q) = ‖log(P^-½ Q P^-½)‖_F = (Σ ln² λ_i(P⁻¹Q))^½."
function dist_spd(P, Q)
    Ri = spdfun(x -> 1 / sqrt(x), P)
    return norm(log.(eigvals(Symmetric(symm(Ri * Q * Ri)))))
end

"Moyenne euclidienne pondérée : minimise ½ Σ w_l ‖P − P_l‖²_F, soit la moyenne arithmétique A."
mean_euclid_spd(Ps, w) = symm(sum(w[l] * Ps[l] for l in eachindex(Ps)))

"Moyenne harmonique pondérée H = (Σ w_l P_l⁻¹)⁻¹."
harmonic_spd(Ps, w) = symm(inv(symm(sum(w[l] * inv(Ps[l]) for l in eachindex(Ps)))))

"""
    karcher_spd(Ps, w; tol, maxit) -> (G, itérations)

Moyenne riemannienne (affine-invariante) : point fixe G ← Exp_G(t Σ w_l Log_G P_l), initialisé par A.
Pas t = 1, divisé par 2 (jusqu'à 1/64) tant que la norme du gradient ne décroît pas : le pas unité
oscille pour des points très dispersés. Arrêt quand ‖G^-½ (Σ w_l Log_G P_l) G^-½‖_F < tol.
"""
function karcher_spd(Ps, w; tol = 1e-12, maxit = 200)
    function grad(G)
        Ri = spdfun(x -> 1 / sqrt(x), G)
        S = sum(w[l] * spdfun(log, Ri * Ps[l] * Ri) for l in eachindex(Ps))   # gradient en coordonnées G^-½·G^-½
        return S, norm(S)
    end
    G = mean_euclid_spd(Ps, w); S, nrm = grad(G)
    for k in 0:maxit
        nrm < tol && return G, k
        R = spdfun(sqrt, G); t = 1.0
        while true
            Gn = symm(R * spdfun(exp, t * S) * R); Sn, nn = grad(Gn)
            if nn < nrm || t <= 1 / 64
                G, S, nrm = Gn, Sn, nn; break
            end
            t /= 2
        end
    end
    return G, maxit
end

"A ⪰ B au sens de Loewner, à la tolérance relative près ; renvoie aussi λ_min(A − B)."
function loewner_ge(A, B; rtol = 1e-10)
    m = eigmin(Symmetric(symm(A - B)))
    return m >= -rtol * opnorm(A), m
end

# ------------------------------------------------------------------ L⁺(n), métrique log-Cholesky (Lin 2019)
strictlow(L) = tril(L, -1)
diagpart(L) = Diagonal(diag(L))

"Exp_L(X) = ⌊L⌋ + ⌊X⌋ + 𝔻(L) exp(𝔻(X) 𝔻(L)⁻¹)."
exp_chol(L, X) = strictlow(L) + strictlow(X) + Diagonal(diag(L) .* exp.(diag(X) ./ diag(L)))

"d²(L,K) = ‖⌊L⌋ − ⌊K⌋‖²_F + ‖log 𝔻(L) − log 𝔻(K)‖²_F."
dist_chol(L, K) = sqrt(norm(strictlow(L) - strictlow(K))^2 + norm(log.(diag(L)) - log.(diag(K)))^2)

"Vecteur tangent en L de longueur log-Cholesky `len`."
function randtangent_chol(L; len = 1.0, rng = Random.default_rng())
    n = size(L, 1)
    S = strictlow(randn(rng, n, n)); d = randn(rng, n)
    s = len / sqrt(norm(S)^2 + norm(d)^2)
    return s * S + Diagonal(s * d .* diag(L))
end

"Moyenne euclidienne pondérée : minimise ½ Σ w_l ‖L − L_l‖²_F, soit L̄ = Σ w_l L_l (diagonale positive)."
mean_euclid_chol(Ls, w) = sum(w[l] * Ls[l] for l in eachindex(Ls))

"Moyenne riemannienne log-Cholesky (forme close, Lin 2019) : Σ w_l ⌊L_l⌋ + exp(Σ w_l log 𝔻(L_l))."
mean_logchol(Ls, w) = sum(w[l] * strictlow(Ls[l]) for l in eachindex(Ls)) +
                      Diagonal(exp.(sum(w[l] * log.(diag(Ls[l])) for l in eachindex(Ls))))

# ------------------------------------------------------------------ commun
"Objectif F(M) = ½ Σ w_l d²(M, X_l) pour une distance `d`."
objective(d, M, Xs, w) = sum(w[l] * d(M, Xs[l])^2 for l in eachindex(Xs)) / 2

end
