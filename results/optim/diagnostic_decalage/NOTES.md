# Diagnostic du décalage (EXPLORATOIRE)

**SYNTHÉTIQUE** (fonction de test) et **EXPLORATOIRE** : diagnostic ajouté après la campagne, à la demande de la relecture, pour voir comment l'erreur du GWO évolue quand l'optimum s'éloigne de 0. Aucun lien avec de vrais loups.

## Protocole

- sphere, D = 10, domaine [-100, 100]^D (celui de la campagne), budget 100000, 30 graines, GWO (1 meute de 30) et PSO (constriction, gbest), paramètres de la campagne.
- Optimum o avec |o_j| = niveau × 100 pour TOUTES les coordonnées, niveaux 0, 10, 25 et 50 % ; signes tirés par `default_rng((graine, 31415))`, flux distinct de celui des algorithmes, identiques pour GWO et PSO et pour tous les niveaux à graine égale (seule l'amplitude varie). Choix : toutes les coordonnées au même |o_j| pour que le niveau soit la seule variable.
- Échec : erreur > 1e-6 (seuil sphere de la campagne, CEC 2005). Wilcoxon apparié GWO vs PSO par niveau (Pratt, erreur avec plancher 1e-8), Holm sur ces 4 tests ; r < 0 : GWO meilleur.
- Durée : 54.4 s de temps réel (8 processus), 240 runs.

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

## Wilcoxon GWO vs PSO par niveau (exploratoire)

| niveau_decalage | p | rang_biserial_GWO_moins_PSO | graines_GWO_gagne | graines_PSO_gagne | graines_egalite | p_holm4 |
|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 0 | 30 | 1 |
| 0.1 | 1.86e-09 | 1 | 0 | 30 | 0 | 7.45e-09 |
| 0.25 | 1.86e-09 | 1 | 0 | 30 | 0 | 7.45e-09 |
| 0.5 | 1.86e-09 | 1 | 0 | 30 | 0 | 7.45e-09 |

Figure : `erreur_vs_decalage.png`.
