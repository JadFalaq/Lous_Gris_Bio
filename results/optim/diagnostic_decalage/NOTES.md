# Diagnostic du décalage (EXPLORATOIRE)

**SYNTHÉTIQUE** (fonction de test) et **EXPLORATOIRE** : diagnostic ajouté après la campagne, à la demande de la relecture, pour voir comment l'erreur du GWO évolue quand l'optimum s'éloigne de 0. Aucun lien avec de vrais loups.

## Protocole

- sphere, D = 10, domaine [-100, 100]^D (celui de la campagne), budget 100000, 30 graines, GWO (1 meute de 30) et PSO (constriction, gbest), paramètres de la campagne.
- Optimum o avec |o_j| = niveau × 100 pour TOUTES les coordonnées, niveaux 0, 10, 25, 50, 75, 90 % ; signes tirés par `default_rng((graine, 31415))`, flux distinct de celui des algorithmes, identiques pour GWO et PSO et pour tous les niveaux à graine égale (seule l'amplitude varie). Choix : toutes les coordonnées au même |o_j| pour que le niveau soit la seule variable.
- Échec : erreur > 1e-6 (seuil sphere de la campagne, CEC 2005). Wilcoxon apparié GWO vs PSO par niveau (Pratt, erreur avec plancher 1e-8), Holm sur ces 6 tests (exploratoire) ; r < 0 : GWO meilleur.
- Comparaison avec la campagne : dans la campagne, o_j ~ U(−0,8 h, 0,8 h) indépendamment par coordonnée (voir `../shifts.csv` et la section « Amplitude des décalages » de `../NOTES.md`) ; ici toutes les coordonnées ont la même amplitude. Ce diagnostic ne contient donc jamais de coordonnée dont l'optimum est proche de 0 sans y être.
- Durée : 108.1 s de temps réel (8 processus), 360 runs.

## Erreur finale

| niveau_decalage | algo | médiane [q25 ; q75] | min / max | échecs |
|---|---|---|---|---|
| 0 | GWO | 0 [0 ; 0] | 0 / 0 | 0/30 |
| 0 | PSO | 1.58e-159 [1.47e-160 ; 1.49e-158] | 3.99e-166 / 1.14e-155 | 0/30 |
| 0.1 | GWO | 1.50e-05 [1.20e-05 ; 2.47e-05] | 4.77e-06 / 3.92e-05 | 30/30 |
| 0.1 | PSO | 0 [0 ; 0] | 0 / 0 | 0/30 |
| 0.25 | GWO | 8.74e-05 [6.99e-05 ; 1.06e-04] | 4.20e-05 / 2.87e-04 | 30/30 |
| 0.25 | PSO | 0 [0 ; 0] | 0 / 1.26e-29 | 0/30 |
| 0.5 | GWO | 3.74e-04 [3.34e-04 ; 6.44e-04] | 1.65e-04 / 0.00116 | 30/30 |
| 0.5 | PSO | 0 [0 ; 0] | 0 / 0 | 0/30 |
| 0.75 | GWO | 9.52e-04 [6.92e-04 ; 0.00124] | 3.93e-04 / 0.00298 | 30/30 |
| 0.75 | PSO | 0 [0 ; 625] | 0 / 1.25e+03 | 11/30 |
| 0.9 | GWO | 0.00102 [8.05e-04 ; 0.00136] | 4.85e-04 / 0.0026 | 30/30 |
| 0.9 | PSO | 150 [100 ; 300] | 0 / 400 | 26/30 |

## Wilcoxon GWO vs PSO par niveau (exploratoire)

| niveau_decalage | p | rang_biserial_GWO_moins_PSO | graines_GWO_gagne | graines_PSO_gagne | graines_egalite | p_holm_niveaux |
|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 0 | 30 | 1 |
| 0.1 | 1.86e-09 | 1 | 0 | 30 | 0 | 1.12e-08 |
| 0.25 | 1.86e-09 | 1 | 0 | 30 | 0 | 1.12e-08 |
| 0.5 | 1.86e-09 | 1 | 0 | 30 | 0 | 1.12e-08 |
| 0.75 | 0.393 | -0.183 | 11 | 19 | 0 | 0.786 |
| 0.9 | 8.01e-08 | -0.957 | 26 | 4 | 0 | 2.40e-07 |

Figure : `erreur_vs_decalage.png`.
