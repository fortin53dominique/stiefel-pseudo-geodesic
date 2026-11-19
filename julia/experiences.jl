# Expériences numériques : géodésiques, quasi-géodésiques et divide & conquer sur St(n,p).
# Usage :  julia --project=. experiences.jl            (toutes les expériences)
#          julia experiences.jl E4                       (une seule)
# Aucune dépendance hors bibliothèque standard (LinearAlgebra, Random, Printf, Statistics).

include("StiefelGeo.jl")
using .StiefelGeo, LinearAlgebra, Random, Printf, Statistics

const WHICH = isempty(ARGS) ? ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11"] : ARGS
mkpath("resultats")

# ------------------------------------------------------------------ E1 : validation Exp/Log
if "E1" in WHICH
    println("\n=== E1. Log(Exp(Δ)) = Δ : précision, itérations (Zimmermann vs Sylvester), échecs")
    rng = MersenneTwister(0)
    for (n, p) in [(6, 3), (10, 4), (20, 5)], r in [0.5, 1.0, 2.0, 2.5, 2.8, 3.0]
        err, it0, it1, fail = Float64[], Int[], Int[], 0
        for _ in 1:20
            X = randstiefel(n, p; rng = rng); D = randtangent(X; len = r, rng = rng)
            Y = exp_c(X, D)
            D1, k1, ok = log_c(X, Y)
            _, k0, _ = log_c(X, Y; sylvester = false)
            ok || (fail += 1)
            push!(err, norm(D1 - D)); push!(it0, k0); push!(it1, k1)
        end
        @printf("St(%d,%d) r=%.1f  erreur médiane %.1e  itér. %4.1f -> %4.1f (Sylvester)  non-convergence %d/20\n",
                n, p, r, median(err), median(it0), median(it1), fail)
    end
end

# ------------------------------------------------------------------ E2 : milieu projeté
if "E2" in WHICH
    println("\n=== E2. ‖polar((X+Y)/2) − milieu géodésique‖ : canonique O(h²), euclidien O(h⁴), exact si p=1 ou p=n")
    rng = MersenneTwister(1)
    for (n, p) in [(6, 3), (10, 4), (5, 1), (4, 4)]
        prev = (NaN, NaN)
        for h in [0.8, 0.4, 0.2, 0.1, 0.05, 0.025]
            ec, ee = Float64[], Float64[]
            for _ in 1:30
                X = randstiefel(n, p; rng = rng); D = randtangent(X; len = h, rng = rng)
                push!(ec, norm(polarproj((X + exp_c(X, D)) / 2)[1] - exp_c(X, D; t = 0.5)))
                push!(ee, norm(polarproj((X + exp_e(X, D)) / 2)[1] - exp_e(X, D; t = 0.5)))
            end
            c, e = median(ec), median(ee)
            @printf("St(%d,%d) h=%.3f  canon %.2e  eucl %.2e  ordres %.2f / %.2f\n",
                    n, p, h, c, e, log2(prev[1] / c), log2(prev[2] / e))
            prev = (c, e)
        end
    end
end

# ------------------------------------------------------------------ E3 : quasi-géodésiques
if "E3" in WHICH
    println("\n=== E3. Quasi-géodésique (Silva Leite / Bendokat–Zimmermann) vs géodésique")
    rng = MersenneTwister(6)
    for (n, p) in [(6, 3), (10, 4), (20, 5)], r in [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
        ratios, accs, fail = Float64[], Float64[], 0
        for _ in 1:40
            X = randstiefel(n, p; rng = rng); Y = exp_c(X, randtangent(X; len = r, rng = rng))
            try
                _, info = quasigeodesic(X, Y)
                push!(ratios, info.length / r); push!(accs, info.acc)
            catch
                fail += 1
            end
        end
        @printf("St(%d,%d) d=%.2f  échecs det R=-1 : %2d/40  L_quasi/d médian %.4f max %.4f  ‖BA‖ %.3f\n",
                n, p, r, fail, isempty(ratios) ? NaN : median(ratios),
                isempty(ratios) ? NaN : maximum(ratios), isempty(accs) ? NaN : median(accs))
    end
end

# ------------------------------------------------------------------ E4 : D&C entre deux points
if "E4" in WHICH
    println("\n=== E4. D&C par milieux projetés entre X et Y = Exp(Δ) : convergence vers quelle courbe ?")
    rng = MersenneTwister(2)
    n, p = 6, 3
    for h in [0.5, 1.0, 2.0]
        X = randstiefel(n, p; rng = rng); D = randtangent(X; len = h, rng = rng)
        Yc, Ye = exp_c(X, D), exp_e(X, D)
        for depth in 1:7
            m = 2^depth
            Nc, Ne = dc_nodes(X, Yc, depth), dc_nodes(X, Ye, depth)
            errc = maximum(norm(Nc[j+1] - exp_c(X, D; t = j / m)) for j in 0:m)
            erre = maximum(norm(Ne[j+1] - exp_e(X, D; t = j / m)) for j in 0:m)
            Lg, _ = polyline_length(Nc); Lq, _ = polyline_length(Nc; mode = :quasi)
            @printf("h=%.1f m=%3d  écart nœuds/géod.canon %.2e  /géod.eucl %.2e  L_geo=%.6f  L_quasi=%.6f  (d=%.1f)\n",
                    h, m, errc, erre, Lg, Lq, h)
        end
    end
end

# ------------------------------------------------------------------ E5 : trajectoires brisées
if "E5" in WHICH
    println("\n=== E5. Trajectoires brisées (K morceaux de longueur ℓ, cassure θ) et reconstructions")
    rng = MersenneTwister(7)
    n, p = 6, 3
    io = open("resultats/E5.csv", "w")
    println(io, "kind,K,ell,theta,L_traj,d_ends,m,L_dc_geo,L_dc_quasi,L_guided")
    for kind in (:geodesic, :quasi, :alternating), (K, ℓ, θ) in [(4, 0.3, 0.0), (8, 0.2, 0.5), (8, 0.25, 1.0), (16, 0.15, 0.6)]
        X0 = randstiefel(n, p; rng = rng)
        P = broken_trajectory(X0, K, ℓ, θ; kind = kind, rng = rng)
        Ltraj = K * ℓ                                   # vitesse constante = ‖Δ‖_c sur chaque morceau
        dends, ok = dist_c(P[1], P[end])
        @printf("[%s] K=%d ℓ=%.2f θ=%.1f : L_traj=%.4f  d(P0,PK)=%.4f%s\n", kind, K, ℓ, θ, Ltraj, dends, ok ? "" : " (log non convergé)")
        for depth in 0:6
            m = 2^depth
            Ng = dc_nodes(P[1], P[end], depth)
            Lg, _ = polyline_length(Ng)
            Lq = NaN
            try
                Lq = polyline_length(Ng; mode = :quasi)[1]
            catch
            end
            # reconstruction guidée : m nœuds pris sur la trajectoire (si m ≤ K), reliés par géodésiques
            Lgd = m <= K ? polyline_length(P[1:(K ÷ m):end])[1] : NaN
            @printf("   m=%2d  L_D&C(géod)=%.4f  L_D&C(quasi)=%.4f  L_guidée=%.4f\n", m, Lg, Lq, Lgd)
            println(io, join((kind, K, ℓ, θ, Ltraj, dends, m, Lg, Lq, Lgd), ","))
        end
        N3 = dc_nodes(P[1], P[end], 3)
        kmax = maximum(kink_angle(N3[j], log_c(N3[j], N3[j-1])[1], log_c(N3[j], N3[j+1])[1]) for j in 2:length(N3)-1)
        @printf("   cassure max aux milieux projetés (m=8) : %.2f°\n", rad2deg(kmax))
    end
    close(io)
end

# ------------------------------------------------------------------ E6 : D&C + leapfrog (Noakes)
if "E6" in WHICH
    println("\n=== E6. Initialisation D&C + relaxation leapfrog -> géodésique canonique, Log à longue distance")
    midc(A, B) = exp_c(A, log_c(A, B)[1] / 2)
    function leapfrog!(N; maxsweep = 2000, tol = 1e-11)
        for s in 1:maxsweep
            move = 0.0
            for parity in (2, 3), j in parity:2:length(N)-1
                new = midc(N[j-1], N[j+1]); move = max(move, norm(new - N[j])); N[j] = new
            end
            move < tol && return s
        end
        return maxsweep
    end
    rng = MersenneTwister(3)
    n, p = 6, 3
    for r in [2.0, 2.8, 3.0, 3.3], trial in 1:3
        X = randstiefel(n, p; rng = rng); D = randtangent(X; len = r, rng = rng); Y = exp_c(X, D)
        Dd, _, okd = log_c(X, Y)
        Nd = dc_nodes(X, Y, 2)                   # 4 morceaux
        s = leapfrog!(Nd)
        Dl = 4 * log_c(X, Nd[2])[1]
        @printf("d=%.1f essai %d : log direct %s (err %.1e) | D&C+leapfrog %d balayages, err %.1e, L=%.6f\n",
                r, trial, !okd ? "KO        " : norm(Dd - D) < 1e-8 ? "même Δ    " : "autre géod", norm(Dd - D), s, norm(Dl - D), polyline_length(Nd)[1])
    end
end

# ------------------------------------------------------------------ E7 : moyenne de Karcher
if "E7" in WHICH
    println("\n=== E7. Moyenne de Karcher (X ← Exp_X(mean Log_X S_l)) vs moyennes projetée / arbre D&C / inductive")
    function karcher(Ss, X0; tol = 1e-10, maxit = 200)
        X = X0
        for k in 0:maxit
            g = sum(log_c(X, S)[1] for S in Ss) / length(Ss)
            norm_c(X, g) < tol && return X, k
            X = exp_c(X, g)
        end
        return X, maxit
    end
    function tree(Ss, mid)
        L = copy(Ss)
        while length(L) > 1
            L = [mid(L[i], L[i+1]) for i in 1:2:length(L)]
        end
        return L[1]
    end
    midpolar(A, B) = polarproj((A + B) / 2)[1]
    midexact(A, B) = exp_c(A, log_c(A, B)[1] / 2)
    function inductive(Ss)
        M = Ss[1]
        for k in 2:length(Ss)
            M = exp_c(M, log_c(M, Ss[k])[1] / k)
        end
        return M
    end
    rng = MersenneTwister(30)
    n, p, N = 10, 4, 16
    for σ in [0.2, 0.5, 0.8, 1.1]
        R = zeros(5, 5)
        for trial in 1:5
            C = randstiefel(n, p; rng = rng)
            Ss = [exp_c(C, randtangent(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:N]
            Pm = polarproj(sum(Ss) / N)[1]
            K, it = karcher(Ss, Pm)
            R[trial, :] = [it, dist_c(K, Pm)[1], dist_c(K, tree(Ss, midpolar))[1],
                           dist_c(K, tree(Ss, midexact))[1], dist_c(K, inductive(Ss))[1]]
        end
        r = median(R; dims = 1)
        @printf("σ=%.1f  itér. Karcher %2.0f | d(·,Karcher): projetée %.2e  arbre polaire %.2e  arbre exact %.2e  inductive %.2e\n",
                σ, r[1], r[2], r[3], r[4], r[5])
    end
end

# ------------------------------------------------------------------ E8 : métrique euclidienne (choix du projet)
if "E8" in WHICH
    println("\n=== E8. Métrique euclidienne : log par tir, D&C, trajectoires, Karcher")
    rng = MersenneTwister(41)
    n, p = 6, 3
    println("-- (a) Log^e(Exp^e(Δ)) = Δ")
    for r in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        its, fail, same, shorter = Int[], 0, 0, 0
        for _ in 1:10
            X = randstiefel(n, p; rng = rng); D = randtangent_e(X; len = r, rng = rng)
            Y = exp_e(X, D)
            D1, k, ok = log_e(X, Y)
            if ok && norm(exp_e(X, D1) - Y) < 1e-9
                push!(its, k)
                norm(D1 - D) < 1e-8 ? (same += 1) : norm(D1) < r - 1e-8 ? (shorter += 1) : nothing
            else
                fail += 1
            end
        end
        @printf("‖Δ‖_F=%.1f  même Δ %2d/10  géodésique plus courte %2d/10  échecs %2d/10  itér. médianes %.0f\n",
                r, same, shorter, fail, isempty(its) ? NaN : median(its))
    end
    println("-- (b) D&C entre X et Exp^e(Δ) : excès relatif de longueur et écart des nœuds")
    for h in [0.5, 1.0, 2.0, 3.0]
        X = randstiefel(n, p; rng = rng); D = randtangent_e(X; len = h, rng = rng); Y = exp_e(X, D)
        for depth in (1, 3, 5)
            m = 2^depth
            Nd = dc_nodes(X, Y, depth)
            err = maximum(norm(Nd[j+1] - exp_e(X, D; t = j / m)) for j in 0:m)
            L, _ = polyline_length(Nd; mode = :euclidean)
            @printf("h=%.1f m=%2d  L/d−1 = %+.1e  écart nœuds %.1e\n", h, m, L / h - 1, err)
        end
    end
    println("-- (c) Trajectoires brisées euclidiennes")
    for (K, ℓ, θ) in [(8, 0.25, 0.0), (8, 0.25, 1.0), (16, 0.15, 0.6)]
        P = broken_trajectory(randstiefel(n, p; rng = rng), K, ℓ, θ; kind = :euclidean, rng = rng)
        d, _ = dist_e(P[1], P[end])
        Ldc = [polyline_length(dc_nodes(P[1], P[end], dd); mode = :euclidean)[1] for dd in (0, 2, 4)]
        Lgd = [polyline_length(P[1:(K ÷ m):end]; mode = :euclidean)[1] for m in (2, 4, K)]
        @printf("K=%d ℓ=%.2f θ=%.1f : L_traj=%.4f d_e=%.4f | D&C m=1,4,16 : %.4f %.4f %.4f | guidée m=2,4,K : %.4f %.4f %.4f\n",
                K, ℓ, θ, K * ℓ, d, Ldc[1], Ldc[2], Ldc[3], Lgd[1], Lgd[2], Lgd[3])
    end
    println("-- (d) Moyenne de Karcher euclidienne, St(10,4), N=16")
    for σ in [0.2, 0.5, 0.8, 1.1]
        R = zeros(4, 2)
        for t in 1:4
            C = randstiefel(10, 4; rng = rng)
            Ss = [exp_e(C, randtangent_e(C; len = σ * abs(randn(rng)) + 1e-3, rng = rng)) for _ in 1:16]
            Pm = polarproj(sum(Ss) / 16)[1]
            K, it = karcher_mean(Ss)
            R[t, :] = [it, dist_e(K, Pm)[1]]
        end
        r = median(R; dims = 1)
        @printf("σ=%.1f  itérations %.0f  d_e(moyenne projetée, Karcher) %.1e\n", σ, r[1], r[2])
    end
end

# ------------------------------------------------------------------ E9 : tripartition + leapfrog
if "E9" in WHICH
    println("\n=== E9. Tripartition (a, b projetés en 1/3, 2/3) + leapfrog vs D&C 4 morceaux + leapfrog")
    midc9(A, B) = exp_c(A, log_c(A, B)[1] / 2)
    function leapfrog9!(N; maxsweep = 2000, tol = 1e-11)
        for s in 1:maxsweep
            move = 0.0
            for parity in (2, 3), j in parity:2:length(N)-1
                new = midc9(N[j-1], N[j+1]); move = max(move, norm(new - N[j])); N[j] = new
            end
            move < tol && return s
        end
        return maxsweep
    end
    trinodes(A, B) = [A, polarproj((2A + B) / 3)[1], polarproj((A + 2B) / 3)[1], B]
    inits = [("D&C 4 morceaux", (A, B) -> dc_nodes(A, B, 2)), ("tripartition   ", trinodes)]
    let A = randstiefel(6, 3; rng = MersenneTwister(1))      # échauffement (compilation)
        B = exp_c(A, randtangent(A; len = 1.0, rng = MersenneTwister(2)))
        for (_, f) in inits; leapfrog9!(f(A, B)); end
    end
    rng = MersenneTwister(3)
    n, p = 6, 3
    for r in [2.0, 2.8, 3.0, 3.3]
        prs = [(A = randstiefel(n, p; rng = rng); (A, exp_c(A, randtangent(A; len = r, rng = rng)))) for _ in 1:10]
        out = Dict{String, Any}()
        for (name, f) in inits
            sw, L, res, tm = Int[], Float64[], Float64[], Float64[]
            for (A, B) in prs
                Nt = f(A, B)
                t = @elapsed (s = leapfrog9!(Nt))
                Dl = (length(Nt) - 1) * log_c(A, Nt[2])[1]
                push!(sw, s); push!(L, polyline_length(Nt)[1]); push!(res, norm(exp_c(A, Dl) - B)); push!(tm, t)
            end
            out[name] = (sw, L, res, tm)
        end
        Lmin = min.(out[inits[1][1]][2], out[inits[2][1]][2])
        for (name, _) in inits
            sw, L, res, tm = out[name]
            @printf("d=%.1f %s : balayages méd %4.0f max %4d | L−Lmin max %.1e | ‖Exp(Log)−B‖ max %.1e | %6.1f ms | non-conv %d/10\n",
                    r, name, median(sw), maximum(sw), maximum(L .- Lmin), maximum(res), 1000median(tm), count(==(2000), sw))
        end
    end
end

# ------------------------------------------------------------------ E10 : Newton sur les nœuds de la tripartition (résultat négatif)
if "E10" in WHICH
    println("\n=== E10. Tripartition : leapfrog vs pas de Newton sur (a, b), Log_a A + Log_a b = 0, Log_b a + Log_b B = 0")
    nlog10 = Ref(0)
    lg10(X, Y) = (nlog10[] += 1; log_c(X, Y)[1])
    mid10(A, B) = exp_c(A, lg10(A, B) / 2)
    tri10(A, B) = [A, polarproj((2A + B) / 3)[1], polarproj((A + 2B) / 3)[1], B]
    function leapfrog10!(Nn; maxsweep = 2000, tol = 1e-11)
        for s in 1:maxsweep
            move = 0.0
            for parity in (2, 3), j in parity:2:length(Nn)-1
                new = mid10(Nn[j-1], Nn[j+1]); move = max(move, norm(new - Nn[j])); Nn[j] = new
            end
            move < tol && return s
        end
        return maxsweep
    end
    # résidu en coordonnées dans des bases de T_a, T_b ; jacobienne par différences finies avant ; pas plein
    function resid10(A, a, b, B, Ba, Bb)
        Fa = lg10(a, A) + lg10(a, b); Fb = lg10(b, a) + lg10(b, B)
        return vcat([dot(e, Fa) for e in Ba], [dot(e, Fb) for e in Bb])
    end
    function newton10!(Nn; tol = 1e-10, maxit = 30, h = 1e-7)
        A, a, b, B = Nn
        for k in 0:maxit
            Ba = StiefelGeo.tangent_basis_e(a); Bb = StiefelGeo.tangent_basis_e(b); m = length(Ba)
            r = resid10(A, a, b, B, Ba, Bb)
            norm(r) < tol && (Nn[2] = a; Nn[3] = b; return k, true)
            J = zeros(2m, 2m)
            for i in 1:m
                J[:, i]     = (resid10(A, exp_c(a, h * Ba[i]), b, B, Ba, Bb) - r) / h
                J[:, m + i] = (resid10(A, a, exp_c(b, h * Bb[i]), B, Ba, Bb) - r) / h
            end
            δ = -(J \ r)
            a = exp_c(a, sum(δ[i] * Ba[i] for i in 1:m))
            b = exp_c(b, sum(δ[m + i] * Bb[i] for i in 1:m))
        end
        Nn[2] = a; Nn[3] = b
        return maxit, false
    end
    function run10(meth, A, B)
        nlog10[] = 0; Nn = tri10(A, B); ok = true
        t = @elapsed begin
            if meth === :leapfrog
                ok = leapfrog10!(Nn) < 2000
            elseif meth === :newton
                _, ok = newton10!(Nn)
            else
                leapfrog10!(Nn; tol = meth); _, ok = newton10!(Nn)
            end
        end
        nl = nlog10[]
        Dl = 3 * log_c(A, Nn[2])[1]
        return (L = polyline_length(Nn)[1], res = norm(exp_c(A, Dl) - B), ok = ok, logs = nl, t = t)
    end
    meths10 = [("leapfrog", :leapfrog), ("Newton seul", :newton), ("leapfrog→1e-2 + Newton", 1e-2), ("leapfrog→1e-1 + Newton", 1e-1)]
    let A = randstiefel(6, 3; rng = MersenneTwister(1))      # échauffement (compilation)
        B = exp_c(A, randtangent(A; len = 1.0, rng = MersenneTwister(2)))
        for (_, m) in meths10; run10(m, A, B); end
    end
    rng = MersenneTwister(3)                                  # mêmes paires qu'E9
    for r in [2.0, 2.8, 3.0, 3.3]
        prs = [(A = randstiefel(6, 3; rng = rng); (A, exp_c(A, randtangent(A; len = r, rng = rng)))) for _ in 1:10]
        R = Dict(nm => [run10(m, A, B) for (A, B) in prs] for (nm, m) in meths10)
        Lmin = [minimum(R[nm][k].L for (nm, _) in meths10) for k in 1:10]
        for (nm, _) in meths10
            x = R[nm]
            lg = [y.logs for y in x]; tm = [y.t for y in x]
            @printf("d=%.1f %-23s : logs méd %5.0f max %5d | L−Lmin max %.1e | ‖Exp(Log)−B‖ max %.1e | %6.1f ms méd, %7.1f max | échecs %d/10\n",
                    r, nm, median(lg), maximum(lg), maximum([y.L for y in x] .- Lmin), maximum([y.res for y in x]),
                    1000median(tm), 1000maximum(tm), count(y -> !y.ok, x))
        end
    end
end

# ------------------------------------------------------------------ E11 : taux de contraction du leapfrog, modèle de Gauss–Seidel
if "E11" in WHICH
    println("\n=== E11. Taux de contraction du leapfrog (m = 4 et m = 3 morceaux) vs modèle ρ_m = (cos(π/m)/cos(√K d/m))²")
    mid11(A, B) = exp_c(A, log_c(A, B)[1] / 2)
    tri11(A, B) = [A, polarproj((2A + B) / 3)[1], polarproj((A + 2B) / 3)[1], B]
    # taux asymptotique : rapport géométrique moyen des déplacements successifs entre 1e-4 et 1e-10
    function rate11(Nn; maxsweep = 3000)
        mv = Float64[]
        for s in 1:maxsweep
            m = 0.0
            for parity in (2, 3), j in parity:2:length(Nn)-1
                new = mid11(Nn[j-1], Nn[j+1]); m = max(m, norm(new - Nn[j])); Nn[j] = new
            end
            push!(mv, m); m < 1e-12 && break
        end
        k = findall(x -> 1e-10 < x < 1e-4, mv)
        length(k) < 3 && return NaN
        return exp((log(mv[k[end]]) - log(mv[k[1]])) / (k[end] - k[1]))
    end
    rho11(m, x) = (cos(pi / m) / cos(x / m))^2              # x = √K d
    function fit11(r4)                                       # √K d tel que ρ_4 = r4
        lo, hi = 0.0, pi - 1e-9
        for _ in 1:100; mid = (lo + hi) / 2; rho11(4, mid) < r4 ? (lo = mid) : (hi = mid); end
        return lo
    end
    @printf("modèle plat : ρ_3 = %.3f, ρ_4 = %.3f, rapport des balayages ln ρ_3 / ln ρ_4 = %.2f ; limite au point conjugué %.2f\n",
            rho11(3, 0), rho11(4, 0), log(rho11(3, 0)) / log(rho11(4, 0)), 4tan(pi / 3) / (3tan(pi / 4)))
    rng = MersenneTwister(3)
    for r in [0.3, 1.0, 2.0, 2.8, 3.0, 3.3]
        r4s, r3s = Float64[], Float64[]
        for _ in 1:10
            A = randstiefel(6, 3; rng = rng); B = exp_c(A, randtangent(A; len = r, rng = rng))
            push!(r4s, rate11(dc_nodes(A, B, 2))); push!(r3s, rate11(tri11(A, B)))
        end
        ok = .!(isnan.(r4s) .| isnan.(r3s))
        pr = [rho11(3, fit11(x)) for x in r4s[ok]]
        @printf("d=%.1f : ρ_4 mesuré %.3f | ρ_3 mesuré %.3f | √K d ajusté %.2f | ρ_3 prédit %.3f | rapport mesuré %.2f, prédit %.2f (%d/10 paires)\n",
                r, median(r4s[ok]), median(r3s[ok]), median(fit11.(r4s[ok])), median(pr),
                median(log.(r3s[ok]) ./ log.(r4s[ok])), median(log.(pr) ./ log.(r4s[ok])), count(ok))
    end
end
