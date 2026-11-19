# Code Julia — géodésiques, quasi-géodésiques et divide & conquer sur St(n,p)

- `StiefelGeo.jl` : module (exp/log canoniques, exp euclidienne, quasi-géodésiques de Silva Leite
  sous forme économique Bendokat–Zimmermann, projection polaire, subdivision D&C, trajectoires brisées ; métrique euclidienne :
  `exp_e`, `log_e` (tir de Gauss–Newton), `dist_e`, `karcher_mean`).
- `experiences.jl` : expériences E1–E9 du rapport (E8 : métrique euclidienne, choix du projet ; E9 : tripartition + leapfrog). `julia experiences.jl` (tout) ou `julia experiences.jl E5`.
  Les tableaux s'affichent ; E5 écrit aussi `resultats/E5.csv`.
- Dépendances : bibliothèque standard uniquement (LinearAlgebra, Random, Printf, Statistics).

Ce code traduit le prototype Python `proto/`. Exécuté le 19/11/2026 (`resultats/sortie.txt`) :
tous les résultats concordent avec le prototype (mêmes ordres de grandeur, mêmes conclusions) ;
les tirages aléatoires diffèrent, donc pas les décimales.

`resultats/sortie.txt` a été produit avec Julia 1.13.4. `resultats/E9_julia-1.10.9.txt` est une seconde exécution
d'E9 sur un autre poste (Julia 1.10.9) : le flux aléatoire de `MersenneTwister` diffère selon la version de Julia,
donc les paires tirées et les nombres de balayages diffèrent ; les fourchettes citées dans le draft couvrent les deux.
