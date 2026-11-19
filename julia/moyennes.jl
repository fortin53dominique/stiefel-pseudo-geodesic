# Moyennes pondérées euclidienne vs riemannienne sur Stiefel, SPD et Cholesky (objectif du draft).
# Usage :  julia moyennes.jl            (M1–M8, petites tailles)
#          julia moyennes.jl M2          (une seule)
#          julia moyennes.jl grand [M1…]  (grandes tailles)
# Petites tailles : St(6,4), St(10,6) ; SPD(6), SPD(10) ; L⁺(6), L⁺(10).
# Grandes tailles : St(50,30), St(100,60) ; SPD(50), SPD(100) ; L⁺(50), L⁺(100) ; sans la moyenne de Karcher
# pour la métrique euclidienne de Stiefel (log par tir à jacobienne par différences finies : ~4200 inconnues
# pour St(100,60), hors de portée). N = 10 points, poids de Dirichlet(1).

include("StiefelGeo.jl")
include("MoyennesGeo.jl")
using .StiefelGeo, .MoyennesGeo, LinearAlgebra, Random, Printf, Statistics

const GRAND = "grand" in ARGS
const WHICH = (a = filter(!=("grand"), ARGS); isempty(a) ? ("grand" in ARGS ? ["M1", "M2", "M3", "M4", "M5", "M8"] : ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]) : a)
const STSIZES = GRAND ? [(50, 30), (100, 60)] : [(6, 4), (10, 6)]
const NSIZES = GRAND ? [50, 100] : [6, 10]
const EUCL = !GRAND                 # Karcher pour la métrique euclidienne de Stiefel (petites tailles seulement)
const STMETRICS = EUCL ? [:canonical, :euclidean] : [:canonical]
const ALPHAS = [-0.5, 0.0, 0.5]   # paramètres de la moyenne log-déterminant α (Chebbi–Moakher 2012)
const KTOL = GRAND ? 1e-10 : 1e-12   # tolérance de Karcher SPD : 1e-12 atteint la précision machine pour n = 100
karcher(Ps, w) = karcher_spd(Ps, w; tol = KTOL)
# dispersions : σ total ; en grande taille, aussi σ · √(dim/55), même dispersion par direction que pour n = 10
spdsigmas(n) = GRAND ? vcat([(σ, "") for σ in [0.2, 0.5, 1.0, 2.0]],
                            [(σ * sqrt(n * (n + 1) / 2 / 55), @sprintf(" (≡ %.1f pour n=10)", σ)) for σ in [0.2, 0.5, 1.0, 2.0]]) :
                       [(σ, "") for σ in [0.2, 0.5, 1.0, 2.0]]
const NPTS, NTRIALS = 10, 20

frob(X, Y) = norm(X - Y)
q(x, a) = quantile(x, a)
mid(x) = median(x)

# moyennes de Stiefel : euclidienne (facteur polaire de la moyenne pondérée), riemanniennes canonique et euclidienne (Karcher)
stiefel_euclid(Ss, w) = polarproj(sum(w[l] * Ss[l] for l in eachindex(Ss)))[1]
dist_c1(X, Y) = dist_c(X, Y)[1]
dist_e1(X, Y) = dist_e(X, Y)[1]

"Une ligne de M1 : comparaison de la moyenne euclidienne ME et de la moyenne riemannienne MR."
function report_m1(label, rows)
    rel   = [r.dEMR / r.disp for r in rows]
    exR   = [r.FR_E / r.FR_R - 1 for r in rows]
    exE   = [r.FE_R / r.FE_E - 1 for r in rows]
    its   = [r.it for r in rows]; tR = [r.tR for r in rows]; tE = [r.tE for r in rows]
    @printf("%-34s | disp %.3f | d(ME,MR)/disp méd %.2e max %.2e | F_R(ME)/F_R(MR)−1 méd %.1e max %.1e | F_E(MR)/F_E(ME)−1 méd %.1e | it. %4.1f | t_R %7.2f ms, t_E %5.3f ms\n",
            label, mid([r.disp for r in rows]), mid(rel), maximum(rel), mid(exR), maximum(exR), mid(exE), mid(its), 1000mid(tR), 1000mid(tE))
end

# ------------------------------------------------------------------ M1 : distance entre moyennes et sous-optimalité croisée
if "M1" in WHICH
    println("\n=== M1. Moyenne euclidienne ME vs riemannienne MR : d_R(ME,MR) / dispersion, excès d'objectif croisé, coût")
    println("    dispersion = (Σ w_l d_R²(MR, X_l))^½ ; F_R, F_E = ½ Σ w_l d² (distance riemannienne, Frobenius) ; médianes sur $NTRIALS tirages de $NPTS points")
    rng = MersenneTwister(100)
    println("-- Stiefel : ME = polar(Σ w_l S_l) ; MR = Karcher (canonique : draft ; euclidienne : choix d'E8)")
    for (n, p) in STSIZES, σ in [0.2, 0.5, 0.8, 1.1]
        rc, re = [], []
        for _ in 1:NTRIALS
            C = randstiefel(n, p; rng = rng); w = dirichlet(NPTS; rng = rng)
            Ss = [exp_c(C, randtangent(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            tE = @elapsed (ME = stiefel_euclid(Ss, w))
            FE(M) = objective(frob, M, Ss, w)
            for (metric, d, out) in filter(x -> x[1] in STMETRICS, [(:canonical, dist_c1, rc), (:euclidean, dist_e1, re)])
                tR = @elapsed ((MR, it) = karcher_mean(Ss; w = w, metric = metric))
                FR(M) = objective(d, M, Ss, w)
                push!(out, (disp = sqrt(2FR(MR)), dEMR = d(ME, MR), FR_E = FR(ME), FR_R = FR(MR),
                            FE_R = FE(MR), FE_E = FE(ME), it = it, tR = tR, tE = tE))
            end
        end
        report_m1(@sprintf("St(%d,%d) σ=%.1f canonique", n, p, σ), rc)
        EUCL && report_m1(@sprintf("St(%d,%d) σ=%.1f euclidienne", n, p, σ), re)
    end
    println("-- SPD : ME = A = Σ w_l P_l ; MR = Karcher affine-invariant (initialisé en A)")
    for n in NSIZES, (σ, lab) in spdsigmas(n)
        rows = []; klrows = []; ldrows = Dict(α => [] for α in ALPHAS)
        for _ in 1:NTRIALS
            C = randspd(n; rng = rng); w = dirichlet(NPTS; rng = rng)
            Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            tE = @elapsed (ME = mean_euclid_spd(Ps, w))
            tR = @elapsed ((MR, it) = karcher(Ps, w))
            tK = @elapsed (MK = mean_klsym_spd(Ps, w))
            FR(M) = objective(dist_spd, M, Ps, w); FE(M) = objective(frob, M, Ps, w)
            push!(rows, (disp = sqrt(2FR(MR)), dEMR = dist_spd(ME, MR), FR_E = FR(ME), FR_R = FR(MR),
                         FE_R = FE(MR), FE_E = FE(ME), it = it, tR = tR, tE = tE))
            push!(klrows, (rel = dist_spd(MK, MR) / sqrt(2FR(MR)), ex = FR(MK) / FR(MR) - 1, tK = tK))
            for α in ALPHAS
                tD = @elapsed ((MD, itD) = mean_ldalpha_spd(Ps, w; α = α))
                push!(ldrows[α], (rel = dist_spd(MD, MR) / sqrt(2FR(MR)), ex = FR(MD) / FR(MR) - 1, t = tD, it = itD))
            end
        end
        report_m1(@sprintf("SPD(%d) σ=%s%s", n, GRAND ? @sprintf("%.2f", σ) : @sprintf("%.1f", σ), lab), rows)
        rl = [r.rel for r in klrows]; ex = [r.ex for r in klrows]
        @printf("   KL_s : MK = A # H (KL symétrisée) | d(MK,MR)/disp méd %.2e max %.2e | F_R(MK)/F_R(MR)−1 méd %.1e max %.1e | t_K %.3f ms\n",
                mid(rl), maximum(rl), mid(ex), maximum(ex), 1000mid([r.tK for r in klrows]))
        for α in ALPHAS
            x = ldrows[α]; rl = [r.rel for r in x]; ex = [r.ex for r in x]
            @printf("   LD α=%+.1f : d(Mα,MR)/disp méd %.2e max %.2e | F_R(Mα)/F_R(MR)−1 méd %.1e max %.1e | it. méd %.0f max %d | t %.3f ms\n",
                    α, mid(rl), maximum(rl), mid(ex), maximum(ex), mid([r.it for r in x]), maximum([r.it for r in x]), 1000mid([r.t for r in x]))
        end
    end
    println("-- Cholesky : ME = L̄ = Σ w_l L_l ; MR = moyenne log-Cholesky (forme close, Lin 2019)")
    for n in NSIZES, (σ, lab) in spdsigmas(n)
        rows = []
        for _ in 1:NTRIALS
            C = cholesky(Symmetric(randspd(n; rng = rng))).L |> Matrix; w = dirichlet(NPTS; rng = rng)
            Ls = [exp_chol(C, randtangent_chol(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            tE = @elapsed (ME = mean_euclid_chol(Ls, w))
            tR = @elapsed (MR = mean_logchol(Ls, w))
            FR(M) = objective(dist_chol, M, Ls, w); FE(M) = objective(frob, M, Ls, w)
            push!(rows, (disp = sqrt(2FR(MR)), dEMR = dist_chol(ME, MR), FR_E = FR(ME), FR_R = FR(MR),
                         FE_R = FE(MR), FE_E = FE(ME), it = 0, tR = tR, tE = tE))
        end
        report_m1(@sprintf("L⁺(%d) σ=%s%s", n, GRAND ? @sprintf("%.2f", σ) : @sprintf("%.1f", σ), lab), rows)
    end
end

# ------------------------------------------------------------------ M2 : inégalité AGHM (ordre de Loewner) et déterminant
if "M2" in WHICH
    println("\n=== M2. Inégalité AGHM au sens de Loewner, H ⪯ M ⪯ A, pour les moyennes à valeurs SPD (mêmes données SPD, L_l = chol(P_l))")
    println("    A arithmétique, H harmonique ; G = Karcher affine-invariant ; L̄L̄ᵀ = Cholesky euclidienne ; MM ᵀ = log-Cholesky")
    println("    violations de M ⪯ A / H ⪯ M sur $NTRIALS tirages ; écart max |log det M − Σ w_l log det P_l| (moyenne géométrique des déterminants)")
    rng = MersenneTwister(200)
    for n in NSIZES, σ in [0.2, 0.5, 1.0, 2.0]
        ldkeys = ["LDα=" * string(α) for α in ALPHAS]
        viol = Dict(k => [0, 0] for k in vcat(["G", "L̄L̄ᵀ", "MMᵀ", "A#H"], ldkeys))
        ldet = Dict(k => Float64[] for k in vcat(["G", "L̄L̄ᵀ", "MMᵀ", "A#H"], ldkeys))
        for _ in 1:NTRIALS
            C = randspd(n; rng = rng); w = dirichlet(NPTS; rng = rng)
            Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            Ls = [Matrix(cholesky(Symmetric(P)).L) for P in Ps]
            A = mean_euclid_spd(Ps, w); H = harmonic_spd(Ps, w)
            Lb = mean_euclid_chol(Ls, w); Mc = mean_logchol(Ls, w)
            geo = sum(w[l] * logdet(Ps[l]) for l in 1:NPTS)
            for (k, M) in vcat([("G", karcher(Ps, w)[1]), ("L̄L̄ᵀ", Lb * Lb'), ("MMᵀ", Mc * Mc'), ("A#H", geomean2_spd(A, H))],
                               [("LDα=" * string(α), mean_ldalpha_spd(Ps, w; α = α)[1]) for α in ALPHAS])
                loewner_ge(A, M)[1] || (viol[k][1] += 1)
                loewner_ge(M, H)[1] || (viol[k][2] += 1)
                push!(ldet[k], logdet(M) - geo)
            end
        end
        @printf("SPD(%2d) σ=%.1f | ", n, σ)
        for k in ("G", "L̄L̄ᵀ", "MMᵀ")
            @printf("%s : M⋠A %2d/%d, H⋠M %2d/%d, log det M − géo ∈ [%+.1e, %+.1e] | ", k, viol[k][1], NTRIALS, viol[k][2], NTRIALS,
                    minimum(ldet[k]), maximum(ldet[k]))
        end
        println()
        k = "A#H"
        @printf("   KL_s : A#H : M⋠A %2d/%d, H⋠M %2d/%d, log det M − géo ∈ [%+.1e, %+.1e]\n", viol[k][1], NTRIALS, viol[k][2], NTRIALS,
                minimum(ldet[k]), maximum(ldet[k]))
        for (α, k) in zip(ALPHAS, ldkeys)
            @printf("   LD α=%+.1f : M⋠A %2d/%d, H⋠M %2d/%d, log det M − géo ∈ [%+.1e, %+.1e]\n", α, viol[k][1], NTRIALS, viol[k][2], NTRIALS,
                    minimum(ldet[k]), maximum(ldet[k]))
        end
    end
end

# ------------------------------------------------------------------ M3 : diagramme du draft (ACP) sur données SPD communes
if "M3" in WHICH
    println("\n=== M3. Diagramme du draft : SPD(n) → (Λ, Q ∈ St(n,p)) → moyennes → λ_τ⁻¹, comparé à la moyenne G dans SPD(n)")
    println("    Λ_τ = moyenne géométrique pondérée des valeurs propres (composante par composante) ; Q_τ = moyenne de Stiefel des p premiers")
    println("    vecteurs propres (signes alignés sur Q_1) ; complément isotrope de valeur propre = moyenne géométrique des n−p dernières.")
    println("    T(G) = même reconstruction appliquée à G (troncature seule) ; le diagramme commute si λ_τ⁻¹(Λ_τ, Q_τ) ≈ T(G).")
    println("    τ = part de la trace portée par les p premières valeurs propres du centre.")
    rng = MersenneTwister(300)
    function recon(Λ, Q, n, p)
        lr = exp(mean(log.(Λ[p+1:n])))
        return Q * Diagonal(Λ[1:p]) * Q' + lr * (I - Q * Q')
    end
    for (n, p) in STSIZES, σ in [0.1, 0.3, 0.6]
        res = Dict(k => Float64[] for k in ("A", "MMᵀ", "trG", "QE", "QRc", "QRe", "tQE", "tQRc", "tQRe"))
        τs = Float64[]
        swaps = 0
        for _ in 1:NTRIALS
            V = Matrix(qr(randn(rng, n, n)).Q)
            λc = exp.(range(1.5, -1.5; length = n)); push!(τs, sum(λc[1:p]) / sum(λc))
            C = Symmetric(V * Diagonal(λc) * V')   # spectre bien séparé
            w = dirichlet(NPTS; rng = rng)
            Ps = [exp_spd(Matrix(C), randtangent_spd(Matrix(C); len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            G = karcher(Ps, w)[1]
            Ls = [Matrix(cholesky(Symmetric(P)).L) for P in Ps]; Mc = mean_logchol(Ls, w)
            Es = [eigen(Symmetric(P); sortby = x -> -x) for P in Ps]
            Qs = [E.vectors[:, 1:p] for E in Es]
            for l in 2:NPTS
                permuted = false
                for j in 1:p
                    s = dot(Qs[l][:, j], Qs[1][:, j])
                    abs(s) < 1 / sqrt(2) && (permuted = true)
                    s < 0 && (Qs[l][:, j] .*= -1)
                end
                swaps += permuted
            end
            Λτ = exp.(sum(w[l] * log.(Es[l].values) for l in 1:NPTS))
            EG = eigen(Symmetric(G); sortby = x -> -x)
            push!(res["A"], dist_spd(mean_euclid_spd(Ps, w), G))
            push!(res["MMᵀ"], dist_spd(Mc * Mc', G))
            TG = recon(EG.values, EG.vectors[:, 1:p], n, p)
            push!(res["trG"], dist_spd(TG, G))
            for (k, Qτ) in [("QE", stiefel_euclid(Qs, w)), ("QRc", karcher_mean(Qs; w = w, metric = :canonical)[1]),
                            ("QRe", EUCL ? karcher_mean(Qs; w = w, metric = :euclidean)[1] : nothing)]
                Qτ === nothing && (push!(res[k], NaN); push!(res["t" * k], NaN); continue)
                R = recon(Λτ, Qτ, n, p)
                push!(res[k], dist_spd(R, G)); push!(res["t" * k], dist_spd(R, TG))
            end
        end
        @printf("SPD(%2d), St(%2d,%d) τ=%.2f σ=%.1f | d_AI(·,G) méd. : A %.3f, log-Chol %.3f, T(G) %.3f | d_AI(λ_τ⁻¹, T(G)) méd. : Q_τ euclidienne %.4f, Karcher canonique %.4f, Karcher euclidienne %.4f | vecteurs propres permutés %d/%d échantillons\n",
                n, n, p, mid(τs), σ, mid(res["A"]), mid(res["MMᵀ"]), mid(res["trG"]), mid(res["tQE"]), mid(res["tQRc"]), mid(res["tQRe"]), swaps, NTRIALS * (NPTS - 1))
    end
end

# ------------------------------------------------------------------ M4 : vérification de deux affirmations du draft (section Cholesky)
if "M4" in WHICH
    let
        println("\n=== M4. Vérifications : contre-exemple AGHM du draft et isométrie supposée entre L⁺(n) et SPD(n)")
        L1 = [6.0 0; -1 4]; L2 = [8.0 0; -6 4]; w = [0.5, 0.5]; Ps = [L1 * L1', L2 * L2']
        A = mean_euclid_spd(Ps, w); H = harmonic_spd(Ps, w)
        Lb = mean_euclid_chol([L1, L2], w); Mc = mean_logchol([L1, L2], w)
        for (k, X) in [("L̄L̄ᵀ, L̄ = (L₁+L₂)/2 (calcul du draft)", Lb * Lb'), ("MMᵀ, M log-Cholesky", Mc * Mc'), ("G affine-invariant", karcher(Ps, w)[1])]
            @printf("%-40s : λ(A − X) = [%8.4f, %8.4f]   λ(X − H) = [%8.4f, %8.4f]\n", k, eigvals(Symmetric(A - X))..., eigvals(Symmetric(X - H))...)
        end
        @printf("A − L̄L̄ᵀ − ¼(L₁−L₂)(L₁−L₂)ᵀ = %.1e  (en général A − L̄L̄ᵀ = Σ w_l (L_l − L̄)(L_l − L̄)ᵀ ⪰ 0)\n",
                norm(A - Lb * Lb' - (L1 - L2) * (L1 - L2)' / 4))
        rng = MersenneTwister(400)
        for n in NSIZES
            r = Float64[]
            for _ in 1:200
                L = Matrix(cholesky(Symmetric(randspd(n; rng = rng))).L); K = Matrix(cholesky(Symmetric(randspd(n; rng = rng))).L)
                push!(r, dist_chol(L, K) / dist_spd(L * L', K * K'))
            end
            @printf("n=%2d : d_logChol(L,K) / d_AI(LLᵀ,KKᵀ) sur 200 paires : min %.3f, médiane %.3f, max %.3f (une isométrie donnerait 1)\n",
                    n, minimum(r), median(r), maximum(r))
        end
    end
end

# ------------------------------------------------------------------ M5 : spectres des moyennes
if "M5" in WHICH
    println("\n=== M5. Spectres des moyennes : valeurs singulières (Stiefel), valeurs propres (SPD, Cholesky)")
    println("-- Stiefel : σ(S̄), S̄ = Σ w_l S_l (σ_i(polar(S̄)) = 1) ; angles principaux θ_i entre ME = polar(S̄) et MR, cos θ_i = σ_i(MEᵀ MR)")
    rng = MersenneTwister(500)
    for (n, p) in STSIZES, σ in [0.2, 0.5, 0.8, 1.1]
        smin, smax, θc, θe = Float64[], Float64[], Float64[], Float64[]
        for _ in 1:NTRIALS
            C = randstiefel(n, p; rng = rng); w = dirichlet(NPTS; rng = rng)
            Ss = [exp_c(C, randtangent(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            sv = svdvals(sum(w[l] * Ss[l] for l in 1:NPTS)); push!(smin, minimum(sv)); push!(smax, maximum(sv))
            ME = stiefel_euclid(Ss, w)
            EUCL || push!(θe, NaN)
            for (metric, out) in filter(x -> x[1] in STMETRICS, [(:canonical, θc), (:euclidean, θe)])
                MR = karcher_mean(Ss; w = w, metric = metric)[1]
                push!(out, rad2deg(acos(clamp(minimum(svdvals(ME' * MR)), -1, 1))))
            end
        end
        @printf("St(%2d,%d) σ=%.1f | σ(S̄) : min méd %.3f [plus petit %.3f], max méd %.3f | angle principal max (ME, MR) méd [max] : canonique %.2f° [%.2f°], euclidienne %.2f° [%.2f°]\n",
                n, p, σ, mid(smin), minimum(smin), mid(smax), mid(θc), maximum(θc), mid(θe), maximum(θe))
    end
    println("-- SPD et Cholesky (mêmes données) : λ des moyennes A, G, L̄L̄ᵀ, MMᵀ, H comparées aux moyennes composante par composante")
    println("   des spectres des P_l (arithmétique λ_a, géométrique λ_g du draft, harmonique λ_h) ; écarts en max_i |log λ_i(M) − log λ_i(réf)|.")
    println("   Weyl : λ_i(H) ≤ λ_i(M) ≤ λ_i(A) pour tout i (plus faible que Loewner) ; L⁺ : λ(L) = diag(L), diag(L̄) = moy. arithm. ≥ diag(M) = moy. géom.")
    for n in NSIZES, σ in [0.2, 0.5, 1.0, 2.0]
        names = Tuple(vcat(["A", "G", "L̄L̄ᵀ", "MMᵀ", "H", "A#H"], ["LDα=" * string(α) for α in ALPHAS]))
        dG = Dict(k => Float64[] for k in names); dg = Dict(k => Float64[] for k in names); weyl = Dict(k => 0 for k in names)
        ga, gh, dL = Float64[], Float64[], Float64[]
        for _ in 1:NTRIALS
            C = randspd(n; rng = rng); w = dirichlet(NPTS; rng = rng)
            Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
            Ls = [Matrix(cholesky(Symmetric(P)).L) for P in Ps]
            Λs = [sort(eigvals(Symmetric(P)); rev = true) for P in Ps]
            λa = sum(w[l] * Λs[l] for l in 1:NPTS); λg = exp.(sum(w[l] * log.(Λs[l]) for l in 1:NPTS))
            λh = 1 ./ sum(w[l] ./ Λs[l] for l in 1:NPTS)
            Lb = mean_euclid_chol(Ls, w); Mc = mean_logchol(Ls, w)
            Ms = Dict("A" => mean_euclid_spd(Ps, w), "G" => karcher(Ps, w)[1], "L̄L̄ᵀ" => Lb * Lb', "MMᵀ" => Mc * Mc', "H" => harmonic_spd(Ps, w))
            Ms["A#H"] = geomean2_spd(Ms["A"], Ms["H"])
            for α in ALPHAS; Ms["LDα=" * string(α)] = mean_ldalpha_spd(Ps, w; α = α)[1]; end
            λ = Dict(k => sort(eigvals(Symmetric(Ms[k])); rev = true) for k in names)
            for k in names
                push!(dG[k], maximum(abs.(log.(λ[k]) - log.(λ["G"])))); push!(dg[k], maximum(abs.(log.(λ[k]) - log.(λg))))
                all(λ["H"] .* (1 - 1e-10) .<= λ[k] .<= λ["A"] .* (1 + 1e-10)) || (weyl[k] += 1)
            end
            push!(ga, maximum(abs.(log.(λa) - log.(λ["A"])))); push!(gh, maximum(abs.(log.(λh) - log.(λ["H"]))))
            push!(dL, maximum(log.(diag(Lb)) - log.(diag(Mc))))
        end
        @printf("SPD(%2d) σ=%.1f | écart à λ(G) méd : ", n, σ)
        for k in ("A", "L̄L̄ᵀ", "MMᵀ", "H"); @printf("%s %.3f, ", k, mid(dG[k])); end
        @printf("| écart à λ_g méd : ")
        for k in ("A", "G", "L̄L̄ᵀ", "MMᵀ", "H"); @printf("%s %.3f, ", k, mid(dg[k])); end
        @printf("| λ(A) vs λ_a %.3f, λ(H) vs λ_h %.3f | Weyl violé : L̄L̄ᵀ %d/%d, MMᵀ %d/%d | L⁺ : log diag(L̄) − log diag(M) max méd %.3f\n",
                mid(ga), mid(gh), weyl["L̄L̄ᵀ"], NTRIALS, weyl["MMᵀ"], NTRIALS, mid(dL))
        @printf("   KL_s : A#H : écart à λ(G) méd %.4f max %.4f, écart à λ_g méd %.3f, Weyl violé %d/%d\n",
                mid(dG["A#H"]), maximum(dG["A#H"]), mid(dg["A#H"]), weyl["A#H"], NTRIALS)
        for α in ALPHAS
            k = "LDα=" * string(α)
            @printf("   LD α=%+.1f : écart à λ(G) méd %.4f max %.4f, écart à λ_g méd %.3f, Weyl violé %d/%d\n",
                    α, mid(dG[k]), maximum(dG[k]), mid(dg[k]), weyl[k], NTRIALS)
        end
    end
end

# ------------------------------------------------------------------ M6 : développement au second ordre (inégalité AGHM des moyennes de Cholesky)
# Z_l = L̄⁻¹(L_l − L̄), E = Σ w_l (·), Δ = diag(E[Z_ii²]), W = L̄⁻¹ V, V = ½ diag(L̄) Δ, B = E[ZᵀZ + Z² + (Z²)ᵀ] :
#   A − L̄L̄ᵀ = L̄ E[ZZᵀ] L̄ᵀ (exact) ; A − H ≈ L̄ E[(Z+Zᵀ)²] L̄ᵀ ; L̄L̄ᵀ − H ≈ L̄ B L̄ᵀ ;
#   MMᵀ − H ≈ L̄ (B − W − Wᵀ) L̄ᵀ ; A − MMᵀ ≈ L̄ (E[ZZᵀ] + W + Wᵀ) L̄ᵀ ; G ≈ (A + H)/2   (erreurs O(ε³))
if "M6" in WHICH
    println("\n=== M6. Développement au second ordre de A, H, L̄L̄ᵀ, MMᵀ, G autour de L̄L̄ᵀ (Z_l = L̄⁻¹(L_l − L̄) d'ordre ε)")
    let
        sy(X) = (X + X') / 2
        function brackets(Ls, w)
            Lb = mean_euclid_chol(Ls, w); N = length(Ls)
            Zs = [Lb \ (Ls[l] - Lb) for l in 1:N]
            E(f) = sum(w[l] * f(Zs[l]) for l in 1:N)
            EZZ = E(Z -> Z * Z'); ES2 = E(Z -> (Z + Z')^2); B = E(Z -> Z' * Z + Z^2 + (Z^2)')
            V = Diagonal(sum(w[l] * diag(Ls[l] - Lb) .^ 2 for l in 1:N) ./ (2 .* diag(Lb))); W = Lb \ V
            return (Lb = Lb, EZZ = EZZ, ES2 = ES2, B = B, BM = B - W - W', AM = EZZ + W + W')
        end
        rng = MersenneTwister(600)
        println("-- (a) erreur relative entre la différence exacte et le terme d'ordre 2 (doit décroître comme ε)")
        n = 6; L0 = Matrix(cholesky(Symmetric(randspd(n; rng = rng))).L); w = dirichlet(10; rng = rng)
        Xs = [tril(randn(rng, n, n)) for _ in 1:10]
        for ε in [1e-1, 1e-2, 1e-3]
            Ls = [L0 + ε * X for X in Xs]; Ps = [L * L' for L in Ls]
            A = mean_euclid_spd(Ps, w); H = harmonic_spd(Ps, w); M = mean_logchol(Ls, w); G = karcher(Ps, w)[1]
            b = brackets(Ls, w); L = b.Lb; r(X, Y) = norm(X - Y) / norm(Y)
            @printf("ε=%.0e : A−H %.1e | A−L̄L̄ᵀ %.1e | L̄L̄ᵀ−H %.1e | MMᵀ−H %.1e | A−MMᵀ %.1e | G−(A+H)/2 rapporté à ‖A−H‖ %.1e\n", ε,
                    r(A - H, L * b.ES2 * L'), r(A - L * L', L * b.EZZ * L'), r(L * L' - H, L * b.B * L'),
                    r(M * M' - H, L * b.BM * L'), r(A - M * M', L * b.AM * L'), norm(G - (A + H) / 2) / norm(A - H))
            @printf("   KL_s : ‖A#H − G‖ / ‖A − H‖ = %.1e\n", norm(geomean2_spd(A, H) - G) / norm(A - H))
            for α in ALPHAS
                Mα = mean_ldalpha_spd(Ps, w; α = α)[1]
                @printf("   LD α=%+.1f : ‖Mα − ((1+α)A + (1−α)H)/2‖ / ‖A − H‖ = %.1e\n", α, norm(Mα - ((1 + α) * A + (1 - α) * H) / 2) / norm(A - H))
            end
        end
        println("-- (b) violations de H ⪯ M prédites par le signe de λ_min(B) et λ_min(B − W − Wᵀ) (données SPD, L_l = chol(P_l), 20 tirages)")
        for n in [6, 10, 50], σ in [0.05, 0.2]
            vL = vM = pL = pM = okL = okM = 0; negAM = 0
            for _ in 1:20
                C = randspd(n; rng = rng); w = dirichlet(10; rng = rng)
                Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:10]
                Ls = [Matrix(cholesky(Symmetric(P)).L) for P in Ps]
                H = harmonic_spd(Ps, w); Lb = mean_euclid_chol(Ls, w); M = mean_logchol(Ls, w); b = brackets(Ls, w)
                aL = !loewner_ge(Lb * Lb', H)[1]; aM = !loewner_ge(M * M', H)[1]
                qL = eigmin(Symmetric(sy(b.B))) < 0; qM = eigmin(Symmetric(sy(b.BM))) < 0
                vL += aL; vM += aM; pL += qL; pM += qM; okL += (aL == qL); okM += (aM == qM)
                negAM += eigmin(Symmetric(sy(b.AM))) < -1e-14 * norm(b.EZZ)
            end
            @printf("n=%2d σ=%.2f : H⋠L̄L̄ᵀ %2d (prédites %2d, accord %2d/20) | H⋠MMᵀ %2d (prédites %2d, accord %2d/20) | E[ZZᵀ]+W+Wᵀ non ⪰ 0 : %d/20\n",
                    n, σ, vL, pL, okL, vM, pM, okM, negAM)
        end
        println("-- (c) 2×2, L̄ diagonale, Z = [0 0; c b] : seuils prédits |corr(b,c)| > √3/2 ≈ 0.866 (L̄L̄ᵀ) et > 1/√2 ≈ 0.707 (MMᵀ)")
        for ρ in [0.6, 0.69, 0.72, 0.85, 0.88, 0.95]
            N = 2000; u = randn(rng, N); v = randn(rng, N); bb = u .- mean(u); c = ρ * u + sqrt(1 - ρ^2) * v; c .-= mean(c)
            w = fill(1 / N, N); Ls = [Diagonal([2.0, 1.0]) + 1e-3 * [0.0 0; c[l] bb[l]] for l in 1:N]
            Ps = [L * L' for L in Ls]; H = harmonic_spd(Ps, w); Lb = mean_euclid_chol(Ls, w); M = mean_logchol(Ls, w)
            @printf("corr(b,c) = %.3f : H⋠L̄L̄ᵀ %-5s  H⋠MMᵀ %-5s\n", cor(bb, c), !loewner_ge(Lb * Lb', H)[1], !loewner_ge(M * M', H)[1])
        end
    end
end

# ------------------------------------------------------------------ M7 : incidence pratique (ampleur des violations, ordre des variables, coût des distances)
if "M7" in WHICH
    println("\n=== M7. Incidence pratique : ampleur des violations AGHM, dépendance à l'ordre des variables, coût des distances")
    let rng = MersenneTwister(700)
        println("-- (a) λ_min(MMᵀ − H) / λ_max(A − H) pour la moyenne log-Cholesky (négatif : MMᵀ passe sous H), 20 tirages")
        for n in [6, 10, 50], σ in [0.5, 2.0]
            r = Float64[]
            for _ in 1:NTRIALS
                C = randspd(n; rng = rng); w = dirichlet(NPTS; rng = rng)
                Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
                M = mean_logchol([Matrix(cholesky(Symmetric(P)).L) for P in Ps], w)
                A = mean_euclid_spd(Ps, w); H = harmonic_spd(Ps, w)
                push!(r, eigmin(Symmetric(M * M' - H)) / eigmax(Symmetric(A - H)))
            end
            @printf("n=%2d σ=%.1f : médiane %+.3f, pire %+.3f\n", n, σ, median(r), minimum(r))
        end
        println("-- (b) ordre des variables : d_AI(M(P_l), Πᵀ M(Π P_l Πᵀ) Π) / dispersion, Π permutation aléatoire, 20 tirages")
        for n in [6, 10], σ in [0.5, 2.0]
            rl = Float64[]; rk = Float64[]; rd = Float64[]
            for _ in 1:NTRIALS
                C = randspd(n; rng = rng); w = dirichlet(NPTS; rng = rng)
                Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
                Π = Matrix(1.0I, n, n)[randperm(rng, n), :]; Pp = [Π * P * Π' for P in Ps]
                lc(Q) = (M = mean_logchol([Matrix(cholesky(Symmetric(P)).L) for P in Q], w); M * M')
                G = karcher(Ps, w)[1]; disp = sqrt(sum(w[l] * dist_spd(G, Ps[l])^2 for l in 1:NPTS))
                push!(rl, dist_spd(lc(Ps), Π' * lc(Pp) * Π) / disp)
                push!(rk, dist_spd(mean_klsym_spd(Ps, w), Π' * mean_klsym_spd(Pp, w) * Π) / disp)
                push!(rd, dist_spd(mean_ldalpha_spd(Ps, w; α = 0.0)[1], Π' * mean_ldalpha_spd(Pp, w; α = 0.0)[1] * Π) / disp)
            end
            @printf("n=%2d σ=%.1f : log-Cholesky méd %.1f %% max %.1f %% | A#H max %.0e | M_0 max %.0e\n", n, σ, 100median(rl), 100maximum(rl), maximum(rk), maximum(rd))
        end
        println("-- (c) coût d'une distance, chaque matrice préparée une fois (Cholesky ou inverse), n = 40, 2000 paires")
        n = 40; Ps = [randspd(n; rng = rng) for _ in 1:20]
        Ls = [Matrix(cholesky(Symmetric(P)).L) for P in Ps]; Is = [Matrix(inv(Symmetric(P))) for P in Ps]
        dkl(i, j) = 0.5 * (dot(Is[j], Ps[i]) + dot(Is[i], Ps[j])) - n
        idx = [(1 + k % 20, 1 + (k + 7) % 20) for k in 1:2000]
        dist_spd(Ps[1], Ps[2]); dist_chol(Ls[1], Ls[2]); dkl(1, 2)        # compilation
        t1 = @elapsed for (i, j) in idx; dist_spd(Ps[i], Ps[j]); end
        t2 = @elapsed for (i, j) in idx; dist_chol(Ls[i], Ls[j]); end
        t3 = @elapsed for (i, j) in idx; dkl(i, j); end
        @printf("par paire : affine-invariante %.3f ms | log-Cholesky %.3f ms | KL symétrisée %.3f ms\n", 1000t1 / 2000, 1000t2 / 2000, 1000t3 / 2000)
    end
end

# ------------------------------------------------------------------ M8 : moyennes de Stiefel fondées sur des divergences, pour le diagramme ACP
if "M8" in WHICH
    println("\n=== M8. Diagramme ACP : choix de Q_τ (p premiers vecteurs propres), écart d_AI(λ_τ⁻¹(Λ_τ, Q_τ), T(G)) comme dans M3")
    println("    (a) Karcher canonique (signes alignés sur Q_1) ; (b) polar(S̄), divergence chordale / mode de Langevin (signes alignés) ;")
    println("    (b') polar(S̄) sans alignement ; (c) p premiers vecteurs propres de Σ w Q Qᵀ (projection, Grassmann / Bingham) ;")
    println("    (d) p premiers vecteurs propres de Σ w Q Λ Qᵀ (projection pondérée) ; (e) p premiers vecteurs propres de A # H")
    println("    (moyenner dans SPD puis tronquer). Λ_τ = moyenne géométrique des spectres, comme dans M3. Médianes sur $NTRIALS tirages.")
    let rng = MersenneTwister(800)
        topp(M, p) = eigen(Symmetric(M); sortby = x -> -x).vectors[:, 1:p]
        recon(Λ, Q, n, p) = Q * Diagonal(Λ[1:p]) * Q' + exp(mean(log.(Λ[p+1:n]))) * (I - Q * Q')
        names = ["(a)", "(b)", "(b')", "(c)", "(d)", "(e)"]
        for (n, p) in STSIZES, σ in [0.1, 0.3, 0.6]
            res = Dict(k => Float64[] for k in names); tm = Dict(k => 0.0 for k in names); swaps = 0
            for _ in 1:NTRIALS
                V = Matrix(qr(randn(rng, n, n)).Q); λc = exp.(range(1.5, -1.5; length = n))
                C = Matrix(Symmetric(V * Diagonal(λc) * V')); w = dirichlet(NPTS; rng = rng)
                Ps = [exp_spd(C, randtangent_spd(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:NPTS]
                G = karcher(Ps, w)[1]
                Es = [eigen(Symmetric(P); sortby = x -> -x) for P in Ps]
                Qraw = [E.vectors[:, 1:p] for E in Es]; Qs = deepcopy(Qraw)
                for l in 2:NPTS
                    permuted = false
                    for j in 1:p
                        s = dot(Qs[l][:, j], Qs[1][:, j]); abs(s) < 1 / sqrt(2) && (permuted = true); s < 0 && (Qs[l][:, j] .*= -1)
                    end
                    swaps += permuted
                end
                Λτ = exp.(sum(w[l] * log.(Es[l].values) for l in 1:NPTS))
                EG = eigen(Symmetric(G); sortby = x -> -x); TG = recon(EG.values, EG.vectors[:, 1:p], n, p)
                cands = [("(a)", () -> karcher_mean(Qs; w = w, metric = :canonical)[1]),
                         ("(b)", () -> stiefel_euclid(Qs, w)),
                         ("(b')", () -> stiefel_euclid(Qraw, w)),
                         ("(c)", () -> topp(sum(w[l] * Qraw[l] * Qraw[l]' for l in 1:NPTS), p)),
                         ("(d)", () -> topp(sum(w[l] * Qraw[l] * Diagonal(Es[l].values[1:p]) * Qraw[l]' for l in 1:NPTS), p)),
                         ("(e)", () -> topp(mean_klsym_spd(Ps, w), p))]
                for (k, f) in cands
                    f()                                             # préchauffage (compilation)
                    t = @elapsed (Q = f()); tm[k] += t
                    push!(res[k], dist_spd(recon(Λτ, Q, n, p), TG))
                end
            end
            @printf("SPD(%3d), St(%3d,%2d) σ=%.1f, permutés %3d/%d |", n, n, p, σ, swaps, NTRIALS * (NPTS - 1))
            for k in names; @printf(" %s %.4f [%.2f ms]", k, median(res[k]), 1000tm[k] / NTRIALS); end
            println()
        end
    end
end
