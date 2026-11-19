# Code Julia — géodésiques, quasi-géodésiques et divide & conquer sur St(n,p)

- `StiefelGeo.jl` : module (exp/log canoniques, exp euclidienne, quasi-géodésiques de Silva Leite
  sous forme économique Bendokat–Zimmermann, projection polaire, subdivision D&C, trajectoires brisées ; métrique euclidienne :
  `exp_e`, `log_e` (tir de Gauss–Newton), `dist_e`, `karcher_mean`).
- `experiences.jl` : expériences E1–E10 du rapport (E8 : métrique euclidienne, choix du projet ; E9 : tripartition + leapfrog ; E10 : Newton sur la tripartition, résultat négatif ; E11 : taux de contraction du leapfrog et modèle de Gauss–Seidel). `julia experiences.jl` (tout) ou `julia experiences.jl E5`.
  Les tableaux s'affichent ; E5 écrit aussi `resultats/E5.csv`.
- Dépendances : bibliothèque standard uniquement (LinearAlgebra, Random, Printf, Statistics).

Ce code traduit le prototype Python `proto/`. Exécuté le 19/11/2026 (`resultats/sortie.txt`) :
tous les résultats concordent avec le prototype (mêmes ordres de grandeur, mêmes conclusions) ;
les tirages aléatoires diffèrent, donc pas les décimales.

`resultats/sortie.txt` a été produit avec Julia 1.13.4. `resultats/E9_julia-1.10.9.txt` est une seconde exécution
d'E9 sur un autre poste (Julia 1.10.9) : le flux aléatoire de `MersenneTwister` diffère selon la version de Julia,
donc les paires tirées et les nombres de balayages diffèrent ; les fourchettes citées dans le draft couvrent les deux.

## Moyennes pondérées euclidienne vs riemannienne (`moyennes.jl`, objectif du draft)

`MoyennesGeo.jl` : SPD(n) avec la métrique affine-invariante du draft (Exp, Log, distance, moyenne de
Karcher, moyenne harmonique) et L⁺(n) avec la métrique log-Cholesky de Lin (2019) (Exp, distance, moyenne
en forme close). `julia moyennes.jl` (M1–M7, environ 1 min) ; sortie dans `resultats/moyennes.txt`.
Tailles St(6,4), St(10,6), SPD(6), SPD(10), L⁺(6), L⁺(10) ; N = 10 points, poids de Dirichlet(1), 20 tirages.

Moyennes comparées :

| variété | moyenne euclidienne ME | moyenne riemannienne MR |
|---|---|---|
| St(n,p) | polar(Σ w_l S_l), minimiseur exact (Procrustes) | Karcher, métrique canonique (draft) et euclidienne (E8) |
| SPD(n) | A = Σ w_l P_l | Karcher affine-invariant |
| L⁺(n) | L̄ = Σ w_l L_l | log-Cholesky, forme close |

- **M1 — écart entre ME et MR.** d_R(ME, MR) rapporté à la dispersion, en médiane :
  - L⁺(n) : 1 % à 9 % ; excès d'objectif F_R(ME)/F_R(MR) − 1 ≤ 1 % ;
  - St(n,p) : 1 % à 12 % (canonique), 0,1 % à 6 % (euclidienne) ; excès ≤ 1,3 % ;
  - SPD(n) : 3 % à 43 % ; excès jusqu'à 19 % pour σ = 2, la moyenne arithmétique est alors un mauvais substitut.
  Karcher : 3 à 16 itérations ; 0,5 à 3 ms pour SPD, 4 à 31 ms pour Stiefel canonique, 18 à 200 ms pour Stiefel
  euclidienne (log par tir), contre quelques µs à 0,04 ms pour les moyennes euclidiennes.
- **M2 — inégalité AGHM (Loewner) H ⪯ M ⪯ A.** G (affine-invariant) la satisfait toujours, avec
  det G = Π det(P_l)^{w_l}. L̄L̄ᵀ ⪯ A toujours, car A − L̄L̄ᵀ = Σ w_l (L_l − L̄)(L_l − L̄)ᵀ, mais H ⪯ L̄L̄ᵀ échoue
  dans 8 à 20 tirages sur 20. La moyenne log-Cholesky MMᵀ a le bon déterminant mais viole H ⪯ M dans
  15 à 20 tirages sur 20 (et une fois M ⪯ A).
- **M3 — diagramme du draft (ACP).** SPD → (Λ, Q ∈ St(n,p)) → moyennes → λ_τ⁻¹, avec τ ≈ 0,9. L'écart à la
  troncature T(G) de la moyenne G vaut 0,002 à 0,1 et croît avec σ ; la moyenne de Karcher canonique de Q est
  la plus proche, mais l'écart entre les trois choix de Q_τ est faible. Des vecteurs propres se permutent
  dès σ = 0,6 (40 échantillons sur 180 pour n = 10), ce qui dégrade la commutation.
- **M5 — spectres.** Toutes les valeurs singulières d'une matrice de Stiefel valent 1 ; on compare donc
  σ(S̄), S̄ = Σ w_l S_l, et les angles principaux entre ME = polar(S̄) et MR (cos θ_i = σ_i(MEᵀMR)).
  σ_min(S̄) descend jusqu'à 0,37 (St(6,4), σ = 1,1) : la projection polaire se dégrade et l'angle principal
  max entre ME et MR, inférieur à 6° en médiane, atteint alors 25° à 29°. Pour SPD et Cholesky (valeurs
  propres triées, écart max_i |log λ_i(M) − log λ_i(·)|) : les spectres des deux moyennes de Cholesky sont
  2 à 3 fois plus proches de λ(G) que ceux de A et H ; la moyenne géométrique composante par composante
  λ_g des spectres (Λ_τ du draft) n'est pas le spectre de G (écart jusqu'à 0,33 pour σ = 2) ; l'ordre de
  Weyl λ_i(H) ≤ λ_i(M) ≤ λ_i(A) tient toujours pour L̄L̄ᵀ et échoue au plus 2 fois sur 20 pour MMᵀ ;
  λ(L) = diag(L), et diag(L̄) (arithmétique) dépasse diag(M) (géométrique) d'au plus 0,022 en log (médiane).
- **M6 — développement au second ordre (proposition 7.1 du draft).** Avec Z_l = L̄⁻¹(L_l − L̄), E = Σ w_l (·),
  Δ = diag(E[Z_ii²]), W = ½(I+N)⁻¹Δ (L̄ = diag(L̄)(I+N)) et B = E[ZᵀZ + Z² + (Z²)ᵀ] :
  A − L̄L̄ᵀ = L̄E[ZZᵀ]L̄ᵀ (exact), A − H ≈ L̄E[(Z+Zᵀ)²]L̄ᵀ, L̄L̄ᵀ − H ≈ L̄BL̄ᵀ, MMᵀ − H ≈ L̄(B−W−Wᵀ)L̄ᵀ,
  A − MMᵀ ≈ L̄(E[ZZᵀ]+W+Wᵀ)L̄ᵀ, G ≈ (A+H)/2, à O(ε³) près. B est une différence de matrices ⪰ 0, d'où les
  violations de H ⪯ M ; en 2×2 (L̄ diagonale, Z = [0 0; c b]), seuils |corr(b,c)| > √3/2 pour L̄L̄ᵀ et > 1/√2
  pour MMᵀ. Vérifié : erreur relative en O(ε), violations prédites dans 239 tirages sur 240, seuils retrouvés.
- **M4 — deux affirmations du draft (section Cholesky).**
  - le contre-exemple AGHM calcule L̄ = (L₁+L₂)/2, la moyenne euclidienne de Cholesky et non la moyenne
    log-Cholesky ; A ⪰ L̄L̄ᵀ y est vrai (A − L̄L̄ᵀ = ¼(L₁−L₂)(L₁−L₂)ᵀ, d'où le « −1e-16 ») et seul H ⪯ L̄L̄ᵀ
    échoue ; la vraie moyenne log-Cholesky viole aussi H ⪯ M (λ_min = −0,248), la conclusion tient ;
  - d_L⁺(L,K) ≠ d_SPD(LLᵀ,KKᵀ) pour la métrique affine-invariante : rapport entre 0,45 et 1,26.

## Moyennes en grande taille (`julia moyennes.jl grand`)

St(50,30), St(100,60), SPD(50), SPD(100), L⁺(50), L⁺(100), environ 14 min ; sortie dans
`resultats/moyennes_grand.txt`. Pour Stiefel, seule la moyenne de Karcher canonique est calculée : le log
de la métrique euclidienne, par tir avec une jacobienne par différences finies, aurait environ 4 200
inconnues pour St(100,60).

- **Normalisation de la dispersion.** À longueur totale σ fixée, l'écart se répartit sur n(n+1)/2
  directions (5 050 pour SPD(100) contre 55 pour SPD(10)) : chaque direction bouge moins et les moyennes se
  rapprochent mécaniquement. M1 donne donc aussi, pour SPD et L⁺, des lignes à dispersion égale par
  direction, σ·√(dim/55), notées « ≡ σ pour n=10 ». Pour Stiefel, cette mise à l'échelle sortirait du rayon
  d'injectivité (≥ 0,89π).
- **M1, à dispersion égale par direction.** d(ME, MR) rapporté à la dispersion, en médiane :
  - SPD(100) : 11 % à 95 % (contre 3 % à 33 % pour SPD(10)) ; excès d'objectif jusqu'à 94 %. La moyenne
    arithmétique se dégrade donc avec la dimension ;
  - L⁺(100) : 0,2 % à 2,3 % ; les deux moyennes de Cholesky restent presque confondues ;
  - Stiefel (σ total) : 0,3 % à 2,9 %.
- **Coût.** Karcher canonique sur Stiefel : 0,1 à 1,8 s, contre moins de 1 ms pour polar(S̄). Karcher SPD :
  10 ms à 2,5 s et 2 à 116 itérations, avec un pas de sécurité (divisé par 2 tant que le gradient ne
  décroît pas ; le pas unité oscille à forte dispersion) et une tolérance de 1e-10 (1e-12 atteint la
  précision machine pour n = 100). Aux trois dispersions les plus fortes, 1, 1 et 4 tirages sur 20 n'ont
  pas atteint la tolérance en 200 itérations ; poursuivis jusqu'à 5 000, 3 convergent (244 à 360
  itérations) et 3 stagnent, mais l'itéré à 200 est à au plus 2,8e-2 de la moyenne obtenue après la
  poursuite des itérations, soit moins de 0,3 % de la dispersion : aucun effet sur les chiffres publiés.
- **M2, AGHM.** G la satisfait toujours ; les deux moyennes de Cholesky violent H ⪯ M dans les 20 tirages,
  pour toutes les dispersions, en taille 50 et 100, et ne violent jamais M ⪯ A.
- **M5, spectres.** L'ordre de Weyl λ_i(H) ≤ λ_i(M) ≤ λ_i(A) n'est jamais violé ; les spectres des moyennes
  de Cholesky sont 1,6 à 2 fois plus proches de λ(G) que ceux de A et H ; λ_g ≠ λ(G) (écart ≤ 0,066).
  Stiefel : σ_min(S̄) ≥ 0,877 et angle principal max entre ME et MR ≤ 3,4°.
- **M3, diagramme ACP.** Le spectre du centre est plus serré, et les vecteurs propres se permutent souvent
  (jusqu'à 90 échantillons sur 180 à σ = 0,6). La moyenne de Karcher canonique de Q est nettement la
  meilleure : 0,057 contre 0,080 pour polar (n = 100, σ = 0,6), 0,117 contre 0,146 (n = 50).
- **M4.** d_logChol / d_AI entre 0,63 et 0,96 : toujours pas une isométrie.

## Moyennes fondées sur des divergences (lignes « KL_s » et « LD α » de `moyennes.jl`)

- **KL symétrisée** (Moakher et Batchelor 2006, lemme 17.4.3) : moyenne A # H, explicite (`mean_klsym_spd`).
- **Log-déterminant α** (Chebbi et Moakher 2012) : solution de Σ w_l (½(1−α)P_l + ½(1+α)P)⁻¹ = P⁻¹ par leur
  algorithme 1 (`mean_ldalpha_spd`, α ∈ {−0,5 ; 0 ; 0,5}) ; validée sur leur formule (26) pour deux matrices
  (écart < 2e-11).
- **Résultats.** Aucune violation de H ⪯ M ⪯ A ni de l'ordre de Weyl (petites et grandes tailles). M_0 est la plus
  proche de G (≤ 4 % de la dispersion en médiane en taille 6 et 10, ≤ 7,6 % en taille 50 et 100 même à dispersion
  extrême), puis A # H. Au second ordre (proposition 7.2 du draft, vérifiée dans M6) : A # H = (A+H)/2 + O(ε⁴),
  M_α = ((1+α)A + (1−α)H)/2 + O(ε³), donc G, A # H et M_0 coïncident à O(ε³). Coût : A # H une racine carrée
  matricielle ; M_α 17 à 202 itérations de N inversions en médiane, d'autant plus que α est grand (moins de 5 ms en taille 10,
  jusqu'à 0,6 s en taille 100).
- **Limite.** Aux dispersions extrêmes, 4 tirages sur 240 atteignent la limite de 10 000 itérations sans la
  tolérance relative de 1e-13 : le résidu du point fixe y est de 1e-13 à 1e-12 (précision machine), et la solution
  à 1e-10 près ; aucun effet sur les résultats.

## M7 — incidence pratique : AGHM contre efficacité de Cholesky

- **Ampleur des violations.** λ_min(MMᵀ − H) vaut, en médiane, −1,1 % à −2,3 % de λ_max(A − H) (pire : −9 %) :
  un effet de second ordre, de la taille des écarts entre moyennes ; l'ordre de Weyl tient, donc les spectres
  utilisés par l'ACP restent encadrés.
- **Ordre des variables.** Permuter les variables, moyenner puis permuter en retour déplace la moyenne log-Cholesky
  de 6 % à 25 % de la dispersion en médiane (jusqu'à 43 %) ; A # H et M_0 sont invariantes (écart < 1e-12).
  La factorisation de Cholesky dépend de l'ordre, arbitraire, des variables : effet bien plus grand que la
  violation AGHM.
- **Coût d'une distance** (n = 40, matrices préparées une fois) : affine-invariante 0,26 ms, log-Cholesky
  0,007 ms, KL symétrisée 0,001 ms (produits scalaires avec les inverses précalculées).
- **Conclusion.** Pour SPD, la KL symétrisée (distance et moyenne A # H explicites) est plus rapide que
  log-Cholesky, invariante par congruence et par inversion, respecte l'inégalité AGHM et coïncide avec G au
  second ordre. Pour un K-means, utiliser des couples cohérents (distance, centre) : affecter selon la distance
  affine-invariante (comme le décrit la section 8 du draft) avec des centres log-Cholesky ne garantit pas la
  décroissance de l'objectif.

## M8 — moyennes de Stiefel fondées sur des divergences, pour le diagramme ACP

Choix de Q_τ comparés par l'écart d_AI(λ_τ⁻¹(Λ_τ, Q_τ), T(G)) de M3 (petites tailles dans `resultats/moyennes.txt`,
St(50,30) et St(100,60) dans `resultats/moyennes_grand.txt`, obtenus par `julia moyennes.jl grand M8` : chaque
expérience a sa propre graine, la sortie est celle d'une exécution complète) :

- (a) Karcher canonique, signes alignés : référence riemannienne, coûteuse (jusqu'à 18 s par moyenne en St(100,60)) ;
- (b) polar(S̄) : divergence chordale, mode de Langevin, moyenne projetée de Bouchard et al. ; proche de (a) pour un
  coût négligeable, mais (b') sans alignement des signes, l'écart est 3,5 à 120 fois plus grand ;
- (c) vecteurs propres de Σ w Q Qᵀ (projection grassmannienne) : bon sous-espace mais ordre des vecteurs perdu
  (valeurs propres toutes proches de 1) ; l'ACP relève d'une variété de drapeaux, pas d'une grassmannienne ;
- (d) vecteurs propres de Σ w Q Λ Qᵀ : l'ordre est rétabli, indépendant des signes, meilleur que (a) partout ;
- (e) vecteurs propres de A # H (moyenner dans SPD puis tronquer) : meilleur partout, y compris quand les vecteurs
  propres se permutent (105 échantillons sur 180 en St(100,60), σ = 0,6 : 0,024 contre 0,094 pour (a)), en 7 ms ;
  favorisé par construction puisque T(G) repose sur G et A # H ≈ G au second ordre.

Conclusion : pour l'ACP de matrices SPD, fermer le diagramme dans SPD (vecteurs et valeurs propres d'une moyenne fondée
sur une divergence), sans logarithme de Stiefel ni alignement ; la machinerie géodésique de Stiefel ne reste utile que
pour des données qui sont des repères par nature, avec polar(S̄) comme choix économique.

## E11 — pourquoi la tripartition divise par deux le nombre de balayages

Linéarisé autour de la géodésique, en courbure constante K, le leapfrog sur m morceaux de longueur d/m
est un Gauss–Seidel sur un opérateur tridiagonal (déplacer une extrémité de δ déplace le milieu de
δ / (2 cos(√K d/m)), champs de Jacobi), de taux de contraction

    ρ_m = ( cos(π/m) / cos(√K d/m) )²

- plat : ρ_3 = 1/4, ρ_4 = 1/2, donc exactement deux fois moins de balayages (ln ρ_3 / ln ρ_4 = 2) ;
- près du point conjugué (√K d → π) : ρ_m → 1 pour tout m (ralentissement observé), et le rapport tend
  vers 4 tan(π/3) / (3 tan(π/4)) ≈ 2.31 ;
- en ajustant √K d sur ρ_4 mesuré, le modèle prédit ρ_3 mesuré à 3 décimales près pour d de 0.3 à 3.3
  (rapports 2.00 à 2.27) ;
- moins de morceaux convergent plus vite, mais chaque milieu demande un log sur 2d/m : m = 3 est le plus
  petit nombre de morceaux pour lequel ce log reste plus court que d.

Près du cut locus, d²(X, Y) = min_k ℓ_k(X, Y)² sur les familles de géodésiques joignant X et Y : le choix
de branche devient combinatoire, d'où les écarts observés (moins de balayages à d = 3.3 qu'à d = 3,
convergence vers une géodésique plus courte que 3.3, √K d ajusté plus faible, non-convergence isolée ;
convergence de Newton vers une géodésique non minimale en E10).

## Pistes explorées, non retenues (hors draft)

### E10 — pas de Newton sur les nœuds intérieurs de la tripartition : résultat négatif

On résout F(a, b) = (Log_a A + Log_a b, Log_b a + Log_b B) = 0, condition pour que A, a, b, B soit
une géodésique ; seuls des logs sur d/3 sont nécessaires. Newton plein, jacobienne 24 × 24 par
différences finies (St(6,3)), soit environ 100 logs par itération contre 2 par balayage de leapfrog.
Mêmes paires qu'E9 (Julia 1.13.4) ; coût en nombre de logs, médiane [max] :

| d   | leapfrog  | Newton seul                        | leapfrog jusqu'à 1e-2 puis Newton |
|-----|-----------|------------------------------------|-----------------------------------|
| 2.0 | 51 [56]   | 404 [404]                          | 212 [212]                         |
| 2.8 | 102 [168] | 554 [3100], 1 divergence           | 318 [322]                         |
| 3.0 | 161 [690] | 704 [1704], 1 géodésique non minimale | 321 [1214], 1 géodésique non minimale |
| 3.3 | 99 [388]  | 704 [3100], 1 divergence           | 323 [470]                         |

- Newton seul, depuis les points projetés, n'est pas fiable (divergences, géodésique non minimale).
- Après quelques balayages de leapfrog, Newton converge en 2 à 3 itérations (quadratique), mais coûte
  2 à 4 fois plus que le leapfrog seul en médiane ; le pire cas n'est guère mieux borné.
- Newton cherche un zéro de F, donc n'importe quelle géodésique entre A et B ; le leapfrog, qui raccourcit
  le chemin, reste du côté de la géodésique minimale. Près du cut locus, deux géodésiques de longueurs
  voisines coexistent (écart 2.7e-3 à d = 3.0).
- Pistes écartées : mise à jour de Broyden, pas amorti, jacobienne exacte (champs de Jacobi), méthode
  d'ordre 3 (Chebyshev/Halley, dérivées secondes trop coûteuses ; l'ordre n'est pas le facteur limitant).

### Sur-relaxation du leapfrog (non testée)

Le leapfrog est une itération de type Gauss–Seidel ; une sur-relaxation (SOR, ou accélération de
Chebyshev) déplacerait chaque nœud au-delà du milieu : a ← Exp_a(ω Log_a(milieu)), 1 < ω < 2, sans
dérivées ni logs supplémentaires. Gain attendu marginal (seulement sur les cas lents près du cut locus)
au prix du réglage de ω et d'un risque de quitter le côté de la géodésique minimale : non testée.
