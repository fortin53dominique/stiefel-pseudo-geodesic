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
