# Diagnostic du décalage (EXPLORATOIRE)

**SYNTHÉTIQUE** (fonction de test) et **EXPLORATOIRE** : diagnostic ajouté après la campagne, à la demande de la relecture, pour voir comment l'erreur du GWO évolue quand l'optimum s'éloigne de 0. Aucun lien avec de vrais loups.

> **MODE --quick : aucune conclusion.** 3 graines et budget de 3000, uniquement pour vérifier que le diagnostic tourne.

## Protocole

- sphere, D = 10, domaine [-100, 100]^D (celui de la campagne), budget 3000, 3 graines, GWO (1 meute de 30) et PSO (constriction, gbest), paramètres de la campagne.
- Optimum o avec |o_j| = niveau × 100 pour TOUTES les coordonnées, niveaux 0, 10, 25, 50, 75, 90 % ; signes tirés par `default_rng((graine, 31415))`, flux distinct de celui des algorithmes, identiques pour GWO et PSO et pour tous les niveaux à graine égale (seule l'amplitude varie). Choix : toutes les coordonnées au même |o_j| pour que le niveau soit la seule variable.
- Échec : erreur > 1e-6 (seuil sphere de la campagne, CEC 2005). Wilcoxon apparié GWO vs PSO par niveau (Pratt, erreur avec plancher 1e-8), Holm sur ces 6 tests (exploratoire) ; r < 0 : GWO meilleur.
- Comparaison avec la campagne : dans la campagne, o_j ~ U(−0,8 h, 0,8 h) indépendamment par coordonnée (voir `../shifts.csv` et la section « Amplitude des décalages » de `../NOTES.md`) ; ici toutes les coordonnées ont la même amplitude. Ce diagnostic ne contient donc jamais de coordonnée dont l'optimum est proche de 0 sans y être.
- Durée : 1.7 s de temps réel (8 processus), 36 runs.

## Erreur finale

| niveau_decalage | algo | médiane [q25 ; q75] | min / max | échecs |
|---|---|---|---|---|
| 0 | GWO | 3.17e-11 [2.27e-11 ; 3.83e-11] | 1.38e-11 / 4.50e-11 | 0/3 |
| 0 | PSO | 0.0634 [0.0442 ; 0.139] | 0.025 / 0.214 | 3/3 |
| 0.1 | GWO | 0.0137 [0.0111 ; 0.0149] | 0.00843 / 0.0161 | 3/3 |
| 0.1 | PSO | 0.023 [0.0145 ; 0.111] | 0.00606 / 0.199 | 3/3 |
| 0.25 | GWO | 0.122 [0.0946 ; 0.135] | 0.0677 / 0.148 | 3/3 |
| 0.25 | PSO | 0.0491 [0.031 ; 0.217] | 0.013 / 0.384 | 3/3 |
| 0.5 | GWO | 0.242 [0.226 ; 0.287] | 0.21 / 0.331 | 3/3 |
| 0.5 | PSO | 0.0497 [0.034 ; 0.0501] | 0.0183 / 0.0504 | 3/3 |
| 0.75 | GWO | 0.778 [0.626 ; 0.889] | 0.474 / 1 | 3/3 |
| 0.75 | PSO | 0.00469 [0.00392 ; 313] | 0.00315 / 625 | 3/3 |
| 0.9 | GWO | 0.767 [0.671 ; 0.783] | 0.574 / 0.799 | 3/3 |
| 0.9 | PSO | 300 [150 ; 350] | 9.72e-04 / 400 | 3/3 |

## Wilcoxon GWO vs PSO par niveau (exploratoire)

| niveau_decalage | p | rang_biserial_GWO_moins_PSO | graines_GWO_gagne | graines_PSO_gagne | graines_egalite | p_holm_niveaux |
|---|---|---|---|---|---|---|
| 0 | 0.25 | -1 | 3 | 0 | 0 | 1 |
| 0.1 | 0.75 | -0.333 | 2 | 1 | 0 | 1 |
| 0.25 | 1 | 0 | 1 | 2 | 0 | 1 |
| 0.5 | 0.25 | 1 | 0 | 3 | 0 | 1 |
| 0.75 | 1 | 0 | 1 | 2 | 0 | 1 |
| 0.9 | 0.5 | -0.667 | 2 | 1 | 0 | 1 |

Figure : `erreur_vs_decalage.png`.
