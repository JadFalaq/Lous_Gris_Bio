# Diagnostics exploratoires de la phase 1 (SYNTHÉTIQUE)

Scripts écrits par l'agent relecteur lors de la relecture de la phase 1, puis intégrés au dépôt par l'agent optim.
Ils ne font pas partie du protocole de la campagne : ce sont des **diagnostics exploratoires**, cités dans
`results/optim/NOTES.md`. Ils se lancent depuis la racine du projet.

| Script | Rôle | Sortie |
|---|---|---|
| `../../tests/reference/gwo_mirjalili.py` | GWO de référence, transcription littérale de GWO.m (Mirjalili 2014) ; `ref_gwo` (scalaire) et `ref_gwo_vec` (vectorisé) | stdout |
| `gwo_invariant.py` | sphere décalée : GWO.m littéral, sa version vectorisée et une variante invariante par translation D = \|C·(L − X)\| | `results/optim/diagnostics/gwo_reference_sphere_dec.csv` |
| `pso_bord.py` | rosenbrock décalé : PSO du projet (écrêtage, vitesse mise à 0) vs bord réfléchissant vs écrêtage avec vitesse conservée | `results/optim/diagnostics/pso_bord.csv` |

```
.venv/bin/python experiments/diagnostics/gwo_invariant.py            # graines 0..5, environ 1 min 30
.venv/bin/python experiments/diagnostics/gwo_invariant.py --modes vec --seeds 0 1 2 3 4 5 6 7
.venv/bin/python experiments/diagnostics/pso_bord.py 20 28           # environ 7 s
.venv/bin/python tests/reference/gwo_mirjalili.py sphere 0 1 2       # référence vs projet
```

Le diagnostic du décalage de l'optimum (sphere, 0 à 90 % de la demi-largeur) est intégré à
`experiments/run_optim.py --diagnostic` (sorties dans `results/optim/diagnostic_decalage/`).
