"""E2 : le milieu arithmétique projeté P((X+Y)/2) est-il le milieu géodésique ?
Comparaison avec le milieu de la géodésique canonique et de la géodésique euclidienne (métrique induite)."""
import numpy as np
from stiefel import *

rng = np.random.default_rng(1)
hs = [0.8, 0.4, 0.2, 0.1, 0.05, 0.025]
for (n, p) in [(6, 3), (10, 4), (5, 1), (4, 4)]:
    print(f"--- St({n},{p})   erreur ||P((X+Y)/2) - milieu||_F  (médiane sur 30 tirages)")
    prev = None
    for h in hs:
        ec, ee = [], []
        for _ in range(30):
            X = rand_stiefel(n, p, rng)
            D = rand_tangent(X, rng, h)
            Yc = exp_c(X, D); Mc = exp_c(X, D, 0.5)
            Ye = exp_e(X, D); Me = exp_e(X, D, 0.5)
            ec.append(np.linalg.norm(polar((X + Yc) / 2)[0] - Mc))
            ee.append(np.linalg.norm(polar((X + Ye) / 2)[0] - Me))
        ec, ee = np.median(ec), np.median(ee)
        rate = "" if prev is None else f"  ordres: canon {np.log2(prev[0]/ec):.2f}, eucl {np.log2(prev[1]/ee):.2f}"
        print(f"h={h:6.3f}  canon={ec:.2e}  eucl={ee:.2e}{rate}")
        prev = (ec, ee)
