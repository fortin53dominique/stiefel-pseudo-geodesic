"""
    StiefelGeo

Géométrie numérique de la variété de Stiefel St(n,p) = {X ∈ ℝ^{n×p} : XᵀX = I_p}.

Conventions (cf. Edelman–Arias–Smith 1998 ; Zimmermann–Hüper 2022 ; Bendokat–Zimmermann 2021) :
- métrique canonique  g_X(Δ₁,Δ₂) = tr(Δ₁ᵀ (I - ½XXᵀ) Δ₂)  (α = 0 dans la famille de Hüper–Markina–Silva Leite)
- métrique euclidienne (induite)  tr(Δ₁ᵀΔ₂)  (α = -½)
- `exp_c`   : exponentielle canonique, EAS (2.42)  [X Q] expm([A -Rᵀ; R 0]) [I;0]
- `exp_e`   : exponentielle euclidienne, EAS (2.41)
- `log_c`   : logarithme canonique de Zimmermann (2017), variante Sylvester (Zimmermann–Hüper 2022, Alg. 4)
- `quasigeodesic` / `quasi_exp` : quasi-géodésiques de Silva Leite et al. sous la forme
  économique de Bendokat–Zimmermann (2021, Prop. 1) ; identiques à β(t)=exp(tΞ)S₁exp(tΩ) du draft.
- `polarproj` : projection (Frobenius) sur St(n,p) = facteur polaire.

Ce module est la traduction du prototype Python validé numériquement (proto/stiefel.py).
"""
module StiefelGeo

using LinearAlgebra, Random

export randstiefel, randtangent, randtangent_e, projtangent, inner_c, norm_c, polarproj,
       exp_c, exp_c_vel, exp_e, exp_e_vel, log_c, dist_c, log_e, dist_e, karcher_mean,
       quasigeodesic, quasi_exp, quasi_exp_vel,
       dc_nodes, dc_nodes_exact, polyline_length, kink_angle, broken_trajectory

sym(A)  = (A + A') / 2
skew(A) = (A - A') / 2

# ------------------------------------------------------------------ points, tangents, métrique
"Point aléatoire (uniforme) de St(n,p)."
function randstiefel(n::Int, p::Int; rng::AbstractRNG = Random.default_rng())
    F = qr(randn(rng, n, p))
    Q = Matrix(F.Q)[:, 1:p]
    return Q * Diagonal(sign.(diag(F.R)))
end

"Projection orthogonale (euclidienne) sur T_X St : Z - X sym(XᵀZ)."
projtangent(X, Z) = Z - X * sym(X' * Z)

"Produit scalaire canonique tr(Δ₁ᵀ(I - ½XXᵀ)Δ₂)."
inner_c(X, D1, D2) = dot(D1, D2) - dot(X' * D1, X' * D2) / 2

norm_c(X, D) = sqrt(max(inner_c(X, D, D), 0.0))

"Vecteur tangent aléatoire de longueur canonique `len`."
function randtangent(X; len = 1.0, rng::AbstractRNG = Random.default_rng())
    D = projtangent(X, randn(rng, size(X)...))
    return len * D / norm_c(X, D)
end

"Projection de Z sur St(n,p) (facteur polaire) ; renvoie aussi les valeurs singulières."
function polarproj(Z)
    F = svd(Z)
    return F.U * F.Vt, F.S
end

# ------------------------------------------------------------------ exponentielles
function _exp_c_blocks(X, D)
    p = size(X, 2)
    A = skew(X' * D)
    F = qr(D - X * (X' * D))
    Q = Matrix(F.Q)[:, 1:p]
    R = Matrix(F.R)[1:p, 1:p]
    M = [A -R'; R zeros(p, p)]
    return Q, M
end

"Exponentielle canonique Exp_X(tΔ)."
function exp_c(X, D; t = 1.0)
    p = size(X, 2)
    Q, M = _exp_c_blocks(X, D)
    E = exp(t * M)
    return X * E[1:p, 1:p] + Q * E[p+1:end, 1:p]
end

"Exp_X(tΔ) et la vitesse de la géodésique au temps t."
function exp_c_vel(X, D; t = 1.0)
    p = size(X, 2)
    Q, M = _exp_c_blocks(X, D)
    E = exp(t * M)
    EM = E * M
    return X * E[1:p, 1:p] + Q * E[p+1:end, 1:p], X * EM[1:p, 1:p] + Q * EM[p+1:end, 1:p]
end

"Exponentielle pour la métrique euclidienne (EAS 2.41)."
function exp_e(X, D; t = 1.0)
    p = size(X, 2)
    A = X' * D
    S = D' * D
    M = [A -S; Matrix(1.0I, p, p) A]
    E = exp(t * M)
    return [X D] * E[:, 1:p] * exp(-t * A)
end

# ------------------------------------------------------------------ logarithme canonique
"""
    log_c(X, Y; tol=1e-12, maxit=500, sylvester=true) -> (Δ, iterations, converged)

Logarithme riemannien canonique (Zimmermann 2017 ; amélioration Sylvester de
Zimmermann–Hüper 2022, Alg. 4). Convergence locale : fiable pour d(X,Y) ≲ 0.8π
(rayon d'injectivité ≥ 0.89π, Rentmeesters).
"""
function log_c(X, Y; tol = 1e-12, maxit = 500, sylvester::Bool = true)
    p = size(X, 2)
    M = X' * Y
    F = qr(Y - X * M)
    Q = Matrix(F.Q)[:, 1:p]
    N = Matrix(F.R)[1:p, 1:p]
    W = [M; N]
    Qf = qr(W).Q * Matrix(1.0I, 2p, 2p)
    V = [W Qf[:, p+1:end]]
    # Procrustes : bloc inférieur droit symétrique semi-défini positif
    Fs = svd(V[p+1:end, p+1:end])
    V[:, p+1:end] = V[:, p+1:end] * (Fs.V * Fs.U')
    if det(V) < 0
        V[:, end] .*= -1
    end
    L = zeros(2p, 2p)
    for k in 0:maxit
        L = skew(real(log(V)))
        C = L[p+1:end, p+1:end]
        if norm(C) < tol
            return X * L[1:p, 1:p] + Q * L[p+1:end, 1:p], k, true
        end
        if sylvester
            B = L[p+1:end, 1:p]
            S = B * B' / 12 - I / 2
            Γ = LinearAlgebra.sylvester(Matrix(S), Matrix(S), -C)   # S Γ + Γ S = C
        else
            Γ = -C
        end
        V[:, p+1:end] = V[:, p+1:end] * exp(Γ)
    end
    return X * L[1:p, 1:p] + Q * L[p+1:end, 1:p], maxit, false
end

"Distance canonique d(X,Y) = ‖Log_X Y‖ (et drapeau de convergence)."
function dist_c(X, Y; kw...)
    D, _, ok = log_c(X, Y; kw...)
    return norm_c(X, D), ok
end

# ------------------------------------------------------------------ métrique euclidienne (choix du projet)
"Vecteur tangent aléatoire de norme de Frobenius `len` (métrique euclidienne)."
function randtangent_e(X; len = 1.0, rng::AbstractRNG = Random.default_rng())
    D = projtangent(X, randn(rng, size(X)...))
    return len * D / norm(D)
end

"Exp euclidienne et vitesse au temps t (différences centrées, erreur ~1e-10)."
function exp_e_vel(X, D; t = 1.0, h = 1e-6)
    return exp_e(X, D; t = t), (exp_e(X, D; t = t + h) - exp_e(X, D; t = t - h)) / (2h)
end

"Base orthonormée (Frobenius) de T_X St : X(E_ij - E_ji)/√2 et X_⊥ e_k e_jᵀ."
function tangent_basis_e(X)
    n, p = size(X)
    Xp = (qr(X).Q * Matrix(1.0I, n, n))[:, p+1:end]
    B = Matrix{Float64}[]
    for i in 1:p, j in i+1:p
        E = zeros(p, p); E[i, j] = 1; E[j, i] = -1
        push!(B, X * E / sqrt(2))
    end
    for k in 1:n-p, j in 1:p
        E = zeros(n - p, p); E[k, j] = 1
        push!(B, Xp * E)
    end
    return B
end

"""
    log_e(X, Y; D0=nothing, tol=1e-12, maxit=50) -> (Δ, iterations, converged)

Logarithme riemannien pour la métrique euclidienne (induite par ℝ^{n×p}) : résout
Exp^e_X(Δ) = Y par tir (Gauss–Newton, jacobienne par différences centrées dans une base
orthonormée de T_X). Départ par défaut : Δ₀ = P_X(Y − X). Convergence quadratique
(2 à 5 itérations jusqu'à ‖Δ‖_F = 3 dans les tests).
"""
function log_e(X, Y; D0 = nothing, tol = 1e-12, maxit = 50, h = 1e-7)
    Bs = tangent_basis_e(X)
    M = reduce(hcat, vec.(Bs))                 # np × d, colonnes orthonormées
    D = D0 === nothing ? projtangent(X, Y - X) : D0
    c = M' * vec(D)
    for k in 0:maxit-1
        D = reshape(M * c, size(X))
        r = vec(exp_e(X, D) - Y)
        norm(r) < tol && return D, k, true
        J = zeros(length(r), length(c))
        for (i, b) in enumerate(Bs)
            J[:, i] = vec((exp_e(X, D + h * b) - exp_e(X, D - h * b)) / (2h))
        end
        c -= J \ r                               # moindres carrés
    end
    return reshape(M * c, size(X)), maxit, false
end

"Distance euclidienne-riemannienne d_e(X,Y) = ‖Log^e_X Y‖_F (et drapeau de convergence)."
function dist_e(X, Y; kw...)
    D, _, ok = log_e(X, Y; kw...)
    return norm(D), ok
end

"""
    karcher_mean(Ss; w=nothing, metric=:euclidean, tol=1e-10, maxit=200) -> (S, iterations)

Moyenne de Karcher : S ← Exp_S(Σ w_l Log_S S_l), initialisée par la moyenne arithmétique
projetée polar(Σ w_l S_l) (Bouchard et al. 2025).
"""
function karcher_mean(Ss; w = nothing, metric::Symbol = :euclidean, tol = 1e-10, maxit = 200)
    N = length(Ss)
    w = w === nothing ? fill(1 / N, N) : w
    S = polarproj(sum(w[l] * Ss[l] for l in 1:N))[1]
    for k in 0:maxit
        g = metric == :euclidean ? sum(w[l] * log_e(S, Ss[l])[1] for l in 1:N) :
                                   sum(w[l] * log_c(S, Ss[l])[1] for l in 1:N)
        nrm = metric == :euclidean ? norm(g) : norm_c(S, g)
        nrm < tol && return S, k
        S = metric == :euclidean ? exp_e(S, g) : exp_c(S, g)
    end
    return S, maxit
end

# ------------------------------------------------------------------ quasi-géodésiques
"""
    quasigeodesic(U, Ũ) -> (γ, info)

Quasi-géodésique de Silva Leite et al. reliant U (t=0) à Ũ (t=1), forme économique
de Bendokat–Zimmermann : γ(t) = (UV cos(tΘ) + Q sin(tΘ)) Vᵀ expm(tA).
`info` contient A, B, la longueur (vitesse constante) √(½‖A‖²+‖B‖²) et la norme
‖BA‖ de l'accélération covariante (γ est géodésique ssi BA = 0).
Lève une erreur si det R = -1 (pas de logarithme réel : Ω du draft indéfini).
"""
function quasigeodesic(U, Ut)
    M = U' * Ut
    K = (Ut - U * M) / M
    F = svd(K)
    Q, th, V = F.U, atan.(F.S), F.V
    G1 = (U * V * Diagonal(cos.(th)) + Q * Diagonal(sin.(th))) * V'
    R = Ut' * G1
    det(R) < 0 && error("det R = -1 : quasi-géodésique indéfinie (pas de log réel)")
    A = skew(real(log(Matrix(R'))))
    B = Diagonal(th) * V'
    len = sqrt(sum(abs2, A) / 2 + sum(abs2, B))
    γ(t) = (U * V * Diagonal(cos.(t .* th)) + Q * Diagonal(sin.(t .* th))) * V' * exp(t * A)
    return γ, (A = A, B = B, Q = Q, length = len, acc = norm(B * A), delta0 = U * A + Q * B)
end

"Retraction R^S de Bendokat–Zimmermann : quasi-géodésique issue de U de vitesse Δ."
function quasi_exp(U, D; t = 1.0)
    A = skew(U' * D)
    F = svd(D - U * (U' * D))
    return (U * F.V * Diagonal(cos.(t .* F.S)) + F.U * Diagonal(sin.(t .* F.S))) * F.V' * exp(t * A)
end

"Point et vitesse de la quasi-géodésique t ↦ R^S_U(tΔ)."
function quasi_exp_vel(U, D; t = 1.0)
    A = skew(U' * D)
    F = svd(D - U * (U' * D))
    s, V, Q = F.S, F.V, F.U
    eA = exp(t * A)
    G = (U * V * Diagonal(cos.(t .* s)) + Q * Diagonal(sin.(t .* s))) * V'
    dG = (-U * V * Diagonal(sin.(t .* s) .* s) + Q * Diagonal(cos.(t .* s) .* s)) * V'
    Y = G * eA
    return Y, dG * eA + Y * A
end

# ------------------------------------------------------------------ divide & conquer
"""
    dc_nodes(A, B, depth) -> Vector de 2^depth + 1 nœuds

Subdivision dyadique par milieux arithmétiques projetés : M = polar((A+B)/2), récursivement.
"""
function dc_nodes(A, B, depth::Int)
    depth == 0 && return [A, B]
    M, s = polarproj((A + B) / 2)
    minimum(s) < 1e-8 && error("milieu arithmétique de rang déficient")
    return vcat(dc_nodes(A, M, depth - 1), dc_nodes(M, B, depth - 1)[2:end])
end

"Même subdivision avec le vrai milieu canonique Exp_A(½ Log_A B) (référence)."
function dc_nodes_exact(A, B, depth::Int)
    depth == 0 && return [A, B]
    D, _, _ = log_c(A, B)
    M = exp_c(A, D / 2)
    return vcat(dc_nodes_exact(A, M, depth - 1), dc_nodes_exact(M, B, depth - 1)[2:end])
end

"""
    polyline_length(nodes; mode=:geodesic)

Longueur de la courbe obtenue en reliant les nœuds consécutifs par des géodésiques
canoniques (`:geodesic`, via log_c), euclidiennes (`:euclidean`, via log_e, longueur de
Frobenius) ou des quasi-géodésiques (`:quasi`, forme close, métrique canonique).
"""
function polyline_length(nodes; mode::Symbol = :geodesic)
    L, ok = 0.0, true
    for (a, b) in zip(nodes[1:end-1], nodes[2:end])
        if mode == :geodesic
            d, c = dist_c(a, b); L += d; ok &= c
        elseif mode == :euclidean
            d, c = dist_e(a, b); L += d; ok &= c
        else
            _, info = quasigeodesic(a, b); L += info.length
        end
    end
    return L, ok
end

"Écart à π (radians) de l'angle entre deux directions en X : 0 = pas de cassure."
function kink_angle(X, U, V)
    c = inner_c(X, U, V) / (norm_c(X, U) * norm_c(X, V))
    return π - acos(clamp(c, -1, 1))
end

"""
    broken_trajectory(X0, K, ℓ, θ; kind=:geodesic, rng) -> points P₀,…,P_K

K morceaux de longueur ℓ ; morceaux géodésiques canoniques (`:geodesic`, `exp_c`),
géodésiques euclidiennes (`:euclidean`, `exp_e`, longueur de Frobenius) ou quasi-géodésiques
(`:quasi`, `quasi_exp`). À chaque jonction la vitesse est continue en direction à un angle θ près
(θ = 0 : C¹ ; θ > 0 : point d'inflexion/cassure contrôlée dans une direction aléatoire).
"""
function broken_trajectory(X0, K::Int, ℓ, θ; kind::Symbol = :geodesic,
                           rng::AbstractRNG = Random.default_rng())
    P = [X0]
    if kind == :alternating
        # Krakowski–Machado–Silva Leite–Batista : morceaux géodésiques alternativement
        # horizontaux (Grassmann, SᵀΔ = 0) et verticaux (Δ = SΩ) ; θ est ignoré (coins à 90°).
        for k in 1:K
            S = P[end]
            if isodd(k)
                D = randn(rng, size(S)...); D -= S * (S' * D)
            else
                Z = randn(rng, size(S, 2), size(S, 2)); D = S * skew(Z)
            end
            D *= ℓ / norm_c(S, D)
            push!(P, polarproj(exp_c(S, D))[1])
        end
        return P
    end
    D = kind == :euclidean ? randtangent_e(X0; len = ℓ, rng = rng) : randtangent(X0; len = ℓ, rng = rng)
    for _ in 1:K
        Y, V = kind == :geodesic ? exp_c_vel(P[end], D) :
               kind == :euclidean ? exp_e_vel(P[end], D) : quasi_exp_vel(P[end], D)
        Y, _ = polarproj(Y)                       # nettoyage de l'orthonormalité (≈1e-15)
        push!(P, Y)
        V = projtangent(Y, V)
        ip(A, B) = kind == :euclidean ? dot(A, B) : inner_c(Y, A, B)
        u = V / sqrt(ip(V, V))
        ξ = projtangent(Y, randn(rng, size(Y)...))
        ξ -= ip(ξ, u) * u
        ξ /= sqrt(ip(ξ, ξ))
        D = ℓ * (cos(θ) * u + sin(θ) * ξ)
    end
    return P
end

end # module
