# Phase 1 – Optimisation : GWO, multi-meutes, PSO, recherche aléatoire

**SYNTHÉTIQUE** : fonctions de test mathématiques. Ces résultats ne disent rien de vrais loups ; la hiérarchie alpha/beta/delta est une abstraction algorithmique (Mech 1999).

*Section générée automatiquement par `experiments/run_optim.py` à partir des CSV ; ne pas la modifier à la main.*

> **MODE --quick** : 3 graines et petit budget, uniquement pour vérifier que tout tourne. Aucune conclusion à en tirer.

## Protocole (fixé avant l'exécution de la campagne)

- Dimension D = 10, budget = 3000 évaluations par run, identique pour tous les algorithmes (CEC 2005 : 10 000 x D ; Suganthan et al. 2005). Graines : 3 (0..2), aléa par `np.random.default_rng(seed)` uniquement.
- 5 fonctions (sphere, rosenbrock, rastrigin, ackley, griewank ; domaines de Mirjalili 2014) en versions non décalée et décalée = 10 problèmes. Décalage : optimum o ~ U(0.8 lb, 0.8 ub), tiré par `default_rng((graine, 20190, indice_fonction))`, flux distinct de celui des algorithmes, identique pour tous les algorithmes à graine égale, différent d'une graine à l'autre.
- Rosenbrock non décalée : optimum en (1,…,1), pas en 0 (rosen(0) = D - 1 = 9). Le biais vers l'origine y est mesuré par la position finale (λ ci-dessous), pas seulement par le score.
- Algorithmes (paramètres de la littérature, non réglés) : GWO (Mirjalili 2014, 30 loups, a linéaire 2 → 0) ; GWO-10 (meute de 10) ; MP-3x10 (3 meutes de 10, migration en anneau de 10 % toutes les 10 itérations) ; MP-3x10-sansmig (mêmes meutes, sans migration) ; PSO à constriction (Clerc & Kennedy 2002, χ = 0.72984, c1 = c2 = 2.05, 30 particules, gbest) ; RS (recherche aléatoire).
- Erreur = f(best_x) − f*. Pour les tests et les rangs, une erreur < 1e-8 vaut 0 (CEC 2005).
- **Seuil d'échec** (fixé avant les résultats) : erreur finale > 1e-6 pour sphere, > 1e-2 pour rosenbrock, rastrigin, ackley, griewank. Justification : niveaux de précision fixés de CEC 2005 (1e-6 pour les fonctions unimodales F1-F5, 1e-2 pour F6-F25, dont Rosenbrock décalée F6) ; ils sont externes à cette étude, donc non choisis au vu des résultats.
- **Modes d'échec** (règle fixée avant les résultats) : *stagnation* si l'erreur finale est ≥ 0.9 × l'erreur à mi-budget ; c'est une *convergence prématurée* si de plus la distance normalisée de la population à son guide est < 1e-3 à mi-budget (population déjà effondrée), sinon *stagnation (diversité conservée)* ; *progression lente* sinon (encore > 10 % de gain sur la 2e moitié). Pour les variantes GWO, « progression lente » ne signifie PAS « budget insuffisant » : a(t) est indexé sur le budget, la descente finale est programmée par a → 0.
- Statistiques : Friedman (blocs = graines) par problème pour le groupe principal (GWO, MP-3x10, PSO, RS) et pour l'ablation (GWO, GWO-10, MP-3x10-sansmig, MP-3x10), plus un Friedman sur les 10 problèmes (blocs = problèmes, valeur = médiane, Demšar 2006) par groupe ; Wilcoxon signé apparié par graine (zero_method = Pratt) sur les 6 paires du groupe principal et les 3 contrastes de l'ablation ; taille d'effet = corrélation rang-bisériale appariée (Kerby 2014 ; r < 0 : le premier algorithme a les plus petites erreurs). Holm local (par problème et par groupe) et Holm **global sur tous les tests de la campagne**, α = 0.05.

## Durées mesurées

- Ce fichier a été régénéré par `--reanalyse` depuis `runs_par_graine.csv` (aucun nouveau run). 180 runs ; somme des durées des runs 30 s, durée médiane d'un run 0.13 s (max 0.52 s). La durée murale de la campagne n'est pas stockée dans les CSV (voir l'analyse manuelle).

## Erreur finale : médiane [q25 ; q75] et échecs sur 3 graines

| probleme | algo | médiane [q25 ; q75] | min / max | échecs |
|---|---|---|---|---|
| sphere_nondec | GWO | 3.17e-11 [2.27e-11 ; 3.83e-11] | 1.38e-11 / 4.50e-11 | 0/3 |
| sphere_nondec | GWO-10 | 6.00e-23 [5.12e-23 ; 9.06e-22] | 4.23e-23 / 1.75e-21 | 0/3 |
| sphere_nondec | MP-3x10-sansmig | 3.09e-06 [3.07e-06 ; 9.59e-06] | 3.05e-06 / 1.61e-05 | 3/3 |
| sphere_nondec | MP-3x10 | 1.62e-06 [1.20e-06 ; 3.73e-06] | 7.85e-07 / 5.85e-06 | 2/3 |
| sphere_nondec | PSO | 0.0634 [0.0442 ; 0.139] | 0.025 / 0.214 | 3/3 |
| sphere_nondec | RS | 5.92e+03 [5.69e+03 ; 7e+03] | 5.46e+03 / 8.07e+03 | 3/3 |
| rosenbrock_nondec | GWO | 7.09 [6.8 ; 7.16] | 6.51 / 7.23 | 3/3 |
| rosenbrock_nondec | GWO-10 | 6.27 [6.2 ; 7.86] | 6.13 / 9.46 | 3/3 |
| rosenbrock_nondec | MP-3x10-sansmig | 8.13 [7.55 ; 8.17] | 6.96 / 8.2 | 3/3 |
| rosenbrock_nondec | MP-3x10 | 8.12 [8.1 ; 8.42] | 8.08 / 8.72 | 3/3 |
| rosenbrock_nondec | PSO | 7.6 [7.01 ; 168] | 6.41 / 329 | 3/3 |
| rosenbrock_nondec | RS | 4.91e+06 [3.84e+06 ; 6.50e+06] | 2.78e+06 / 8.10e+06 | 3/3 |
| rastrigin_nondec | GWO | 11.7 [9.81 ; 24.8] | 7.95 / 37.9 | 3/3 |
| rastrigin_nondec | GWO-10 | 6.4 [3.2 ; 6.81] | 5.90e-12 / 7.22 | 2/3 |
| rastrigin_nondec | MP-3x10-sansmig | 6.72 [5.73 ; 11.2] | 4.74 / 15.8 | 3/3 |
| rastrigin_nondec | MP-3x10 | 21.7 [14 ; 28.6] | 6.34 / 35.5 | 3/3 |
| rastrigin_nondec | PSO | 10.4 [9.41 ; 10.6] | 8.46 / 10.9 | 3/3 |
| rastrigin_nondec | RS | 78.7 [75.5 ; 79.2] | 72.2 / 79.7 | 3/3 |
| ackley_nondec | GWO | 1.59e-06 [1.50e-06 ; 5.02e-06] | 1.42e-06 / 8.45e-06 | 0/3 |
| ackley_nondec | GWO-10 | 4.90e-12 [2.70e-12 ; 9.46e-12] | 5.04e-13 / 1.40e-11 | 0/3 |
| ackley_nondec | MP-3x10-sansmig | 8.32e-04 [7.69e-04 ; 9.48e-04] | 7.06e-04 / 0.00106 | 0/3 |
| ackley_nondec | MP-3x10 | 4.32e-04 [3.17e-04 ; 7.21e-04] | 2.02e-04 / 0.00101 | 0/3 |
| ackley_nondec | PSO | 0.19 [0.182 ; 0.691] | 0.175 / 1.19 | 3/3 |
| ackley_nondec | RS | 17.7 [17.2 ; 17.9] | 16.8 / 18.1 | 3/3 |
| griewank_nondec | GWO | 0.0647 [0.0532 ; 0.0943] | 0.0417 / 0.124 | 3/3 |
| griewank_nondec | GWO-10 | 0.0728 [0.0364 ; 0.0826] | 1.22e-20 / 0.0925 | 2/3 |
| griewank_nondec | MP-3x10-sansmig | 0.0651 [0.054 ; 0.0676] | 0.043 / 0.0701 | 3/3 |
| griewank_nondec | MP-3x10 | 0.0466 [0.0411 ; 0.0699] | 0.0356 / 0.0932 | 3/3 |
| griewank_nondec | PSO | 0.326 [0.276 ; 0.446] | 0.226 / 0.566 | 3/3 |
| griewank_nondec | RS | 54.3 [52.3 ; 64] | 50.2 / 73.6 | 3/3 |
| sphere_dec | GWO | 2.58 [1.56 ; 5.91] | 0.54 / 9.23 | 3/3 |
| sphere_dec | GWO-10 | 183 [91.7 ; 200] | 0.268 / 217 | 3/3 |
| sphere_dec | MP-3x10-sansmig | 61.1 [49.6 ; 77] | 38 / 92.8 | 3/3 |
| sphere_dec | MP-3x10 | 1.99 [1.31 ; 8.15] | 0.638 / 14.3 | 3/3 |
| sphere_dec | PSO | 0.128 [0.0762 ; 0.13] | 0.024 / 0.131 | 3/3 |
| sphere_dec | RS | 8.81e+03 [6.33e+03 ; 8.89e+03] | 3.84e+03 / 8.98e+03 | 3/3 |
| rosenbrock_dec | GWO | 148 [84.6 ; 8.18e+03] | 20.8 / 1.62e+04 | 3/3 |
| rosenbrock_dec | GWO-10 | 163 [123 ; 5.36e+03] | 83.2 / 1.06e+04 | 3/3 |
| rosenbrock_dec | MP-3x10-sansmig | 722 [634 ; 1.13e+04] | 546 / 2.19e+04 | 3/3 |
| rosenbrock_dec | MP-3x10 | 3.11e+03 [1.69e+03 ; 1.07e+04] | 270 / 1.83e+04 | 3/3 |
| rosenbrock_dec | PSO | 9.64 [9.49 ; 354] | 9.35 / 699 | 3/3 |
| rosenbrock_dec | RS | 8.16e+06 [8.04e+06 ; 9.10e+06] | 7.93e+06 / 1.01e+07 | 3/3 |
| rastrigin_dec | GWO | 31.3 [20.1 ; 36.5] | 8.84 / 41.6 | 3/3 |
| rastrigin_dec | GWO-10 | 21.2 [18.6 ; 22] | 16 / 22.8 | 3/3 |
| rastrigin_dec | MP-3x10-sansmig | 33.4 [26.8 ; 34.1] | 20.2 / 34.8 | 3/3 |
| rastrigin_dec | MP-3x10 | 44.6 [43.6 ; 47.3] | 42.6 / 50 | 3/3 |
| rastrigin_dec | PSO | 15.6 [14.8 ; 19] | 14.1 / 22.5 | 3/3 |
| rastrigin_dec | RS | 81.3 [80.8 ; 83.3] | 80.4 / 85.3 | 3/3 |
| ackley_dec | GWO | 1.41 [1.03 ; 2.36] | 0.663 / 3.31 | 3/3 |
| ackley_dec | GWO-10 | 3.06 [1.7 ; 6.39] | 0.333 / 9.73 | 3/3 |
| ackley_dec | MP-3x10-sansmig | 1.41 [1.19 ; 4.19] | 0.969 / 6.97 | 3/3 |
| ackley_dec | MP-3x10 | 1.45 [1.33 ; 1.53] | 1.21 / 1.61 | 3/3 |
| ackley_dec | PSO | 0.0668 [0.0503 ; 0.135] | 0.0339 / 0.203 | 3/3 |
| ackley_dec | RS | 18.3 [18.1 ; 18.6] | 18 / 18.9 | 3/3 |
| griewank_dec | GWO | 0.99 [0.927 ; 1.42] | 0.865 / 1.85 | 3/3 |
| griewank_dec | GWO-10 | 0.911 [0.881 ; 1.11] | 0.851 / 1.32 | 3/3 |
| griewank_dec | MP-3x10-sansmig | 1.11 [1.03 ; 3.73] | 0.944 / 6.35 | 3/3 |
| griewank_dec | MP-3x10 | 0.909 [0.833 ; 0.942] | 0.757 / 0.975 | 3/3 |
| griewank_dec | PSO | 0.663 [0.623 ; 0.696] | 0.582 / 0.729 | 3/3 |
| griewank_dec | RS | 61.3 [55.9 ; 66.2] | 50.5 / 71 | 3/3 |

## Échecs par graine

Colonnes *post hoc* (définies après une première lecture des résultats, descriptives, sans effet sur les tests) : « coord. piégée en 0 » = au moins une coordonnée de best_x avec |x_j| < 1e-3 (ub − lb) alors que |x*_j| > 1e-2 (ub − lb) ; « coord. au bord » = au moins une coordonnée à moins de 1e-9 (ub − lb) d'une borne.

| problème | algo | échecs | graines en échec | conv. prématurée | stagnation (div.) | progression lente | erreur médiane des échecs | dont coord. piégée en 0 (post hoc) | dont coord. au bord (post hoc) |
|---|---|---|---|---|---|---|---|---|---|
| sphere_nondec | GWO | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | GWO-10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 3.09e-06 | 0 | 0 |
| sphere_nondec | MP-3x10 | 2 | 0 2 | 0 | 0 | 2 | 3.73e-06 | 0 | 0 |
| sphere_nondec | PSO | 3 | toutes | 0 | 0 | 3 | 0.0634 | 0 | 0 |
| sphere_nondec | RS | 3 | toutes | 0 | 2 | 1 | 5.92e+03 | 0 | 0 |
| rosenbrock_nondec | GWO | 3 | toutes | 0 | 3 | 0 | 7.09 | 3 | 0 |
| rosenbrock_nondec | GWO-10 | 3 | toutes | 0 | 3 | 0 | 6.27 | 3 | 0 |
| rosenbrock_nondec | MP-3x10-sansmig | 3 | toutes | 2 | 1 | 0 | 8.13 | 3 | 0 |
| rosenbrock_nondec | MP-3x10 | 3 | toutes | 2 | 1 | 0 | 8.12 | 3 | 0 |
| rosenbrock_nondec | PSO | 3 | toutes | 0 | 0 | 3 | 7.6 | 3 | 0 |
| rosenbrock_nondec | RS | 3 | toutes | 0 | 3 | 0 | 4.91e+06 | 0 | 0 |
| rastrigin_nondec | GWO | 3 | toutes | 0 | 1 | 2 | 11.7 | 0 | 0 |
| rastrigin_nondec | GWO-10 | 2 | 0 1 | 0 | 0 | 2 | 6.81 | 0 | 0 |
| rastrigin_nondec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 6.72 | 0 | 0 |
| rastrigin_nondec | MP-3x10 | 3 | toutes | 0 | 2 | 1 | 21.7 | 0 | 0 |
| rastrigin_nondec | PSO | 3 | toutes | 0 | 0 | 3 | 10.4 | 0 | 0 |
| rastrigin_nondec | RS | 3 | toutes | 0 | 2 | 1 | 78.7 | 0 | 0 |
| ackley_nondec | GWO | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | GWO-10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | MP-3x10-sansmig | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | MP-3x10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | PSO | 3 | toutes | 0 | 0 | 3 | 0.19 | 0 | 0 |
| ackley_nondec | RS | 3 | toutes | 0 | 3 | 0 | 17.7 | 0 | 0 |
| griewank_nondec | GWO | 3 | toutes | 0 | 0 | 3 | 0.0647 | 0 | 0 |
| griewank_nondec | GWO-10 | 2 | 0 2 | 0 | 0 | 2 | 0.0826 | 0 | 0 |
| griewank_nondec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 0.0651 | 0 | 0 |
| griewank_nondec | MP-3x10 | 3 | toutes | 0 | 0 | 3 | 0.0466 | 0 | 0 |
| griewank_nondec | PSO | 3 | toutes | 0 | 0 | 3 | 0.326 | 0 | 0 |
| griewank_nondec | RS | 3 | toutes | 0 | 2 | 1 | 54.3 | 0 | 0 |
| sphere_dec | GWO | 3 | toutes | 0 | 0 | 3 | 2.58 | 1 | 0 |
| sphere_dec | GWO-10 | 3 | toutes | 0 | 0 | 3 | 183 | 0 | 0 |
| sphere_dec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 61.1 | 0 | 0 |
| sphere_dec | MP-3x10 | 3 | toutes | 0 | 0 | 3 | 1.99 | 0 | 0 |
| sphere_dec | PSO | 3 | toutes | 0 | 0 | 3 | 0.128 | 0 | 0 |
| sphere_dec | RS | 3 | toutes | 0 | 2 | 1 | 8.81e+03 | 0 | 0 |
| rosenbrock_dec | GWO | 3 | toutes | 0 | 0 | 3 | 148 | 0 | 0 |
| rosenbrock_dec | GWO-10 | 3 | toutes | 0 | 0 | 3 | 163 | 0 | 0 |
| rosenbrock_dec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 722 | 0 | 0 |
| rosenbrock_dec | MP-3x10 | 3 | toutes | 0 | 0 | 3 | 3.11e+03 | 0 | 0 |
| rosenbrock_dec | PSO | 3 | toutes | 0 | 0 | 3 | 9.64 | 0 | 0 |
| rosenbrock_dec | RS | 3 | toutes | 0 | 2 | 1 | 8.16e+06 | 0 | 0 |
| rastrigin_dec | GWO | 3 | toutes | 0 | 2 | 1 | 31.3 | 0 | 1 |
| rastrigin_dec | GWO-10 | 3 | toutes | 0 | 0 | 3 | 21.2 | 0 | 0 |
| rastrigin_dec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 33.4 | 0 | 0 |
| rastrigin_dec | MP-3x10 | 3 | toutes | 0 | 1 | 2 | 44.6 | 1 | 0 |
| rastrigin_dec | PSO | 3 | toutes | 0 | 0 | 3 | 15.6 | 0 | 0 |
| rastrigin_dec | RS | 3 | toutes | 0 | 1 | 2 | 81.3 | 0 | 0 |
| ackley_dec | GWO | 3 | toutes | 0 | 0 | 3 | 1.41 | 0 | 0 |
| ackley_dec | GWO-10 | 3 | toutes | 0 | 1 | 2 | 3.06 | 1 | 0 |
| ackley_dec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 1.41 | 0 | 0 |
| ackley_dec | MP-3x10 | 3 | toutes | 0 | 0 | 3 | 1.45 | 0 | 0 |
| ackley_dec | PSO | 3 | toutes | 0 | 0 | 3 | 0.0668 | 0 | 0 |
| ackley_dec | RS | 3 | toutes | 0 | 3 | 0 | 18.3 | 0 | 0 |
| griewank_dec | GWO | 3 | toutes | 0 | 0 | 3 | 0.99 | 0 | 0 |
| griewank_dec | GWO-10 | 3 | toutes | 0 | 0 | 3 | 0.911 | 0 | 0 |
| griewank_dec | MP-3x10-sansmig | 3 | toutes | 0 | 0 | 3 | 1.11 | 0 | 0 |
| griewank_dec | MP-3x10 | 3 | toutes | 0 | 0 | 3 | 0.909 | 0 | 0 |
| griewank_dec | PSO | 3 | toutes | 0 | 0 | 3 | 0.663 | 0 | 0 |
| griewank_dec | RS | 3 | toutes | 0 | 2 | 1 | 61.3 | 0 | 0 |

## Comparaisons principales (40 Wilcoxon, Holm sur 40)

**Honnêteté sur le statut de cette famille** : ces 4 comparaisons × 10 problèmes figuraient au plan initial, mais la famille de 40 tests a été DÉSIGNÉE comme principale APRÈS avoir vu les résultats de la campagne (à la demande de la relecture). Ce n'est donc pas un plan pré-enregistré. Wilcoxon signé apparié par graine (Pratt) sur l'erreur avec plancher 1e-8 ; Holm sur ces 40 tests seulement. Sens de la taille d'effet : r = rang-bisériale de d = erreur(a) − erreur(b) ; **r < 0 : a meilleur**, r > 0 : b meilleur. Fichier : `comparaisons_principales.csv`.

| comparaison | probleme | p | p_holm40 | rang_biserial | mediane_diff_a_moins_b | graines a / b / égal | conclusion |
|---|---|---|---|---|---|---|---|
| GWO vs PSO | sphere_nondec | 0.25 | 1 | -1 | -0.0634 | 3 / 0 / 0 | pas de différence démontrée |
| GWO vs PSO | rosenbrock_nondec | 0.75 | 1 | -0.333 | -0.374 | 2 / 1 / 0 | pas de différence démontrée |
| GWO vs PSO | rastrigin_nondec | 0.5 | 1 | 0.667 | 3.22 | 1 / 2 / 0 | pas de différence démontrée |
| GWO vs PSO | ackley_nondec | 0.25 | 1 | -1 | -0.19 | 3 / 0 / 0 | pas de différence démontrée |
| GWO vs PSO | griewank_nondec | 0.25 | 1 | -1 | -0.261 | 3 / 0 / 0 | pas de différence démontrée |
| GWO vs PSO | sphere_dec | 0.25 | 1 | 1 | 2.56 | 0 / 3 / 0 | pas de différence démontrée |
| GWO vs PSO | rosenbrock_dec | 0.75 | 1 | 0.333 | 11.2 | 1 / 2 / 0 | pas de différence démontrée |
| GWO vs PSO | rastrigin_dec | 0.5 | 1 | 0.667 | 15.7 | 1 / 2 / 0 | pas de différence démontrée |
| GWO vs PSO | ackley_dec | 0.25 | 1 | 1 | 1.2 | 0 / 3 / 0 | pas de différence démontrée |
| GWO vs PSO | griewank_dec | 0.25 | 1 | 1 | 0.327 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | sphere_nondec | 0.25 | 1 | 1 | 1.62e-06 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rosenbrock_nondec | 0.25 | 1 | 1 | 1.04 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rastrigin_nondec | 1 | 1 | 0 | 9.99 | 1 / 2 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | ackley_nondec | 0.25 | 1 | 1 | 4.24e-04 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | griewank_nondec | 0.5 | 1 | -0.667 | -0.0291 | 2 / 1 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | sphere_dec | 0.75 | 1 | 0.333 | 0.0977 | 1 / 2 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rosenbrock_dec | 0.25 | 1 | 1 | 2.12e+03 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rastrigin_dec | 0.25 | 1 | 1 | 13.3 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | ackley_dec | 0.75 | 1 | -0.333 | -0.199 | 2 / 1 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | griewank_dec | 0.25 | 1 | -1 | -0.107 | 3 / 0 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | sphere_nondec | 0.75 | 1 | -0.333 | -1.43e-06 | 2 / 1 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rosenbrock_nondec | 0.5 | 1 | 0.667 | 0.514 | 1 / 2 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rastrigin_nondec | 0.5 | 1 | 0.667 | 5.91 | 1 / 2 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | ackley_nondec | 0.25 | 1 | -1 | -2.74e-04 | 3 / 0 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | griewank_nondec | 1 | 1 | 0 | 0.00365 | 1 / 2 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | sphere_dec | 0.25 | 1 | -1 | -60.5 | 3 / 0 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rosenbrock_dec | 0.75 | 1 | -0.333 | -276 | 2 / 1 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rastrigin_dec | 0.25 | 1 | 1 | 9.86 | 0 / 3 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | ackley_dec | 1 | 1 | 0 | 0.0392 | 1 / 2 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | griewank_dec | 0.25 | 1 | -1 | -0.205 | 3 / 0 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | sphere_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 3 | pas de différence démontrée |
| GWO-10 vs GWO | rosenbrock_nondec | 1 | 1 | 0 | -0.95 | 2 / 1 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | rastrigin_nondec | 0.25 | 1 | -1 | -7.95 | 3 / 0 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | ackley_nondec | 0.25 | 1 | -1 | -1.59e-06 | 3 / 0 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | griewank_nondec | 0.5 | 1 | -0.667 | -0.051 | 2 / 1 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | sphere_dec | 0.5 | 1 | 0.667 | 174 | 1 / 2 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | rosenbrock_dec | 1 | 1 | 0 | 14.3 | 1 / 2 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | rastrigin_dec | 0.5 | 1 | -0.667 | -15.4 | 2 / 1 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | ackley_dec | 0.75 | 1 | 0.333 | 1.66 | 1 / 2 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | griewank_dec | 0.25 | 1 | -1 | -0.0792 | 3 / 0 / 0 | pas de différence démontrée |

- Significatifs après Holm(40) : 0 sur 40.

## Tests statistiques EXPLORATOIRES (112 tests)

Tout ce qui suit (Friedman, comparaisons contre RS, autres paires, Holm local et global sur 112) est **exploratoire** : à lire comme une description, pas comme une confirmation.

- **Nombre total de tests réalisés : 112** (22 Friedman + 90 Wilcoxon).
- Significatifs à α = 0.05 : 11 sans correction, 1 après Holm local, **1 après Holm global**.
- Parmi les 1 tests qui survivent à Holm global : 0 Wilcoxon opposent un algorithme à RS (triviaux) et 1 Friedman du groupe principal, qui contient RS et en est largement porté ; restent 0 Wilcoxon informatifs (0 PSO contre GWO ou MP-3x10, 0 de l'ablation) et 0 Friedman d'ablation.
- Tests significatifs après Holm local mais PLUS après Holm global : 0.

### Friedman

| probleme | groupe | stat | p | rang_moyen_GWO | rang_moyen_MP-3x10 | rang_moyen_PSO | rang_moyen_RS | rang_moyen_GWO-10 | rang_moyen_MP-3x10-sansmig |
|---|---|---|---|---|---|---|---|---|---|
| sphere_nondec | principal | 9 | 0.0293 | 1 | 2 | 3 | 4 | nan | nan |
| rosenbrock_nondec | principal | 7 | 0.0719 | 1.33 | 2.67 | 2 | 4 | nan | nan |
| rastrigin_nondec | principal | 5.8 | 0.122 | 2 | 2.33 | 1.67 | 4 | nan | nan |
| ackley_nondec | principal | 9 | 0.0293 | 1 | 2 | 3 | 4 | nan | nan |
| griewank_nondec | principal | 8.2 | 0.0421 | 1.67 | 1.33 | 3 | 4 | nan | nan |
| sphere_dec | principal | 8.2 | 0.0421 | 2.33 | 2.67 | 1 | 4 | nan | nan |
| rosenbrock_dec | principal | 8.2 | 0.0421 | 1.67 | 3 | 1.33 | 4 | nan | nan |
| rastrigin_dec | principal | 8.2 | 0.0421 | 1.67 | 3 | 1.33 | 4 | nan | nan |
| ackley_dec | principal | 8.2 | 0.0421 | 2.67 | 2.33 | 1 | 4 | nan | nan |
| griewank_dec | principal | 9 | 0.0293 | 3 | 2 | 1 | 4 | nan | nan |
| (tous, médianes) | principal | 19.6 | 2.09e-04 | 1.9 | 2.4 | 1.7 | 4 | nan | nan |
| sphere_nondec | ablation | 8.11 | 0.0438 | 1.5 | 3.33 | nan | nan | 1.5 | 3.67 |
| rosenbrock_nondec | ablation | 2.2 | 0.532 | 2 | 3.33 | nan | nan | 2 | 2.67 |
| rastrigin_nondec | ablation | 2.2 | 0.532 | 3 | 3 | nan | nan | 1.67 | 2.33 |
| ackley_nondec | ablation | 9 | 0.0293 | 2 | 3 | nan | nan | 1 | 4 |
| griewank_nondec | ablation | 0.2 | 0.978 | 2.67 | 2.67 | nan | nan | 2.33 | 2.33 |
| sphere_dec | ablation | 3.4 | 0.334 | 1.67 | 2 | nan | nan | 3 | 3.33 |
| rosenbrock_dec | ablation | 7.4 | 0.0602 | 1.33 | 3.33 | nan | nan | 1.67 | 3.67 |
| rastrigin_dec | ablation | 5.8 | 0.122 | 2 | 4 | nan | nan | 1.67 | 2.33 |
| ackley_dec | ablation | 0.2 | 0.978 | 2.33 | 2.33 | nan | nan | 2.67 | 2.67 |
| griewank_dec | ablation | 5.4 | 0.145 | 3.33 | 1.33 | nan | nan | 2 | 3.33 |
| (tous, médianes) | ablation | 5.79 | 0.122 | 1.95 | 2.7 | nan | nan | 2.15 | 3.2 |

### Wilcoxon (p brute, Holm global, taille d'effet)

| probleme | groupe | label | p | p_holm_global | sig_global | rang_biserial | frac_a_meilleur |
|---|---|---|---|---|---|---|---|
| sphere_nondec | principal | GWO vs MP-3x10 | 0.25 | 1 | False | -1 | 1 |
| sphere_nondec | principal | GWO vs PSO | 0.25 | 1 | False | -1 | 1 |
| sphere_nondec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| sphere_nondec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | -1 | 1 |
| sphere_nondec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| sphere_nondec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| sphere_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.75 | 1 | False | -0.333 | 0.667 |
| sphere_nondec | ablation | MP-3x10-sansmig vs GWO | 0.25 | 1 | False | 1 | 0 |
| sphere_nondec | ablation | GWO-10 vs GWO | 1 | 1 | False | 0 | 0 |
| rosenbrock_nondec | principal | GWO vs MP-3x10 | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_nondec | principal | GWO vs PSO | 0.75 | 1 | False | -0.333 | 0.667 |
| rosenbrock_nondec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_nondec | principal | MP-3x10 vs PSO | 1 | 1 | False | 0 | 0.333 |
| rosenbrock_nondec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_nondec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.5 | 1 | False | 0.667 | 0.333 |
| rosenbrock_nondec | ablation | MP-3x10-sansmig vs GWO | 0.5 | 1 | False | 0.667 | 0.333 |
| rosenbrock_nondec | ablation | GWO-10 vs GWO | 1 | 1 | False | 0 | 0.667 |
| rastrigin_nondec | principal | GWO vs MP-3x10 | 1 | 1 | False | 0 | 0.667 |
| rastrigin_nondec | principal | GWO vs PSO | 0.5 | 1 | False | 0.667 | 0.333 |
| rastrigin_nondec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| rastrigin_nondec | principal | MP-3x10 vs PSO | 0.5 | 1 | False | 0.667 | 0.333 |
| rastrigin_nondec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| rastrigin_nondec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| rastrigin_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.5 | 1 | False | 0.667 | 0.333 |
| rastrigin_nondec | ablation | MP-3x10-sansmig vs GWO | 0.75 | 1 | False | -0.333 | 0.667 |
| rastrigin_nondec | ablation | GWO-10 vs GWO | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | principal | GWO vs MP-3x10 | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | principal | GWO vs PSO | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.25 | 1 | False | -1 | 1 |
| ackley_nondec | ablation | MP-3x10-sansmig vs GWO | 0.25 | 1 | False | 1 | 0 |
| ackley_nondec | ablation | GWO-10 vs GWO | 0.25 | 1 | False | -1 | 1 |
| griewank_nondec | principal | GWO vs MP-3x10 | 0.5 | 1 | False | 0.667 | 0.333 |
| griewank_nondec | principal | GWO vs PSO | 0.25 | 1 | False | -1 | 1 |
| griewank_nondec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| griewank_nondec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | -1 | 1 |
| griewank_nondec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| griewank_nondec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| griewank_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 1 | 1 | False | 0 | 0.333 |
| griewank_nondec | ablation | MP-3x10-sansmig vs GWO | 1 | 1 | False | 0 | 0.333 |
| griewank_nondec | ablation | GWO-10 vs GWO | 0.5 | 1 | False | -0.667 | 0.667 |
| sphere_dec | principal | GWO vs MP-3x10 | 0.75 | 1 | False | -0.333 | 0.667 |
| sphere_dec | principal | GWO vs PSO | 0.25 | 1 | False | 1 | 0 |
| sphere_dec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| sphere_dec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | 1 | 0 |
| sphere_dec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| sphere_dec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| sphere_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.25 | 1 | False | -1 | 1 |
| sphere_dec | ablation | MP-3x10-sansmig vs GWO | 0.25 | 1 | False | 1 | 0 |
| sphere_dec | ablation | GWO-10 vs GWO | 0.5 | 1 | False | 0.667 | 0.333 |
| rosenbrock_dec | principal | GWO vs MP-3x10 | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_dec | principal | GWO vs PSO | 0.75 | 1 | False | 0.333 | 0.333 |
| rosenbrock_dec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_dec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | 1 | 0 |
| rosenbrock_dec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_dec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| rosenbrock_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.75 | 1 | False | -0.333 | 0.667 |
| rosenbrock_dec | ablation | MP-3x10-sansmig vs GWO | 0.25 | 1 | False | 1 | 0 |
| rosenbrock_dec | ablation | GWO-10 vs GWO | 1 | 1 | False | 0 | 0.333 |
| rastrigin_dec | principal | GWO vs MP-3x10 | 0.25 | 1 | False | -1 | 1 |
| rastrigin_dec | principal | GWO vs PSO | 0.5 | 1 | False | 0.667 | 0.333 |
| rastrigin_dec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| rastrigin_dec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | 1 | 0 |
| rastrigin_dec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| rastrigin_dec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| rastrigin_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.25 | 1 | False | 1 | 0 |
| rastrigin_dec | ablation | MP-3x10-sansmig vs GWO | 0.75 | 1 | False | 0.333 | 0.333 |
| rastrigin_dec | ablation | GWO-10 vs GWO | 0.5 | 1 | False | -0.667 | 0.667 |
| ackley_dec | principal | GWO vs MP-3x10 | 0.75 | 1 | False | 0.333 | 0.333 |
| ackley_dec | principal | GWO vs PSO | 0.25 | 1 | False | 1 | 0 |
| ackley_dec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| ackley_dec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | 1 | 0 |
| ackley_dec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| ackley_dec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| ackley_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 1 | 1 | False | 0 | 0.333 |
| ackley_dec | ablation | MP-3x10-sansmig vs GWO | 0.75 | 1 | False | 0.333 | 0.333 |
| ackley_dec | ablation | GWO-10 vs GWO | 0.75 | 1 | False | 0.333 | 0.333 |
| griewank_dec | principal | GWO vs MP-3x10 | 0.25 | 1 | False | 1 | 0 |
| griewank_dec | principal | GWO vs PSO | 0.25 | 1 | False | 1 | 0 |
| griewank_dec | principal | GWO vs RS | 0.25 | 1 | False | -1 | 1 |
| griewank_dec | principal | MP-3x10 vs PSO | 0.25 | 1 | False | 1 | 0 |
| griewank_dec | principal | MP-3x10 vs RS | 0.25 | 1 | False | -1 | 1 |
| griewank_dec | principal | PSO vs RS | 0.25 | 1 | False | -1 | 1 |
| griewank_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.25 | 1 | False | -1 | 1 |
| griewank_dec | ablation | MP-3x10-sansmig vs GWO | 0.75 | 1 | False | 0.333 | 0.333 |
| griewank_dec | ablation | GWO-10 vs GWO | 0.25 | 1 | False | -1 | 1 |

## Ablation du multi-meutes

- **MP-3x10 vs MP-3x10-sansmig** (effet de la migration (meutes de 10, itérations égales)) : MP-3x10 significativement meilleur (Holm global) sur 0 problème(s) [] ; significativement pire sur 0 [] ; non significatif sur 10.
- **MP-3x10-sansmig vs GWO** (1 meute de 30 vs 3 meutes indépendantes de 10 (itérations égales)) : MP-3x10-sansmig significativement meilleur (Holm global) sur 0 problème(s) [] ; significativement pire sur 0 [] ; non significatif sur 10.
- **GWO-10 vs GWO** (taille de meute 10 vs 30 (budget égal, 3x plus d'itérations pour GWO-10)) : GWO-10 significativement meilleur (Holm global) sur 0 problème(s) [] ; significativement pire sur 0 [] ; non significatif sur 10.

## Amplitude des décalages de la campagne (`shifts.csv`)

Recalculés depuis `benchmarks.py` (aucun run). Pour chaque (fonction, graine) : norme ‖o‖₂ en % de la norme du vecteur des demi-largeurs (√D × demi-largeur), et max_j |o_j| en % de la demi-largeur. Rappel : o_j ~ U(−0,8 h, 0,8 h), donc ‖o‖ / ‖h‖ ≈ 0,8 / √3 ≈ 46 % en moyenne. Dans le diagnostic `diagnostic_decalage/`, toutes les coordonnées ont |o_j| = niveau × h : la norme ET le max valent exactement le niveau (0 %, 10 %, 25 %, 50 %, 75 %, 90 %).

| fonction | mesure | médiane | q25 | q75 | min | max |
|---|---|---|---|---|---|---|
| sphere | ‖o‖ / ‖h‖ (%) | 40.9 | 35.9 | 44.3 | 30.9 | 47.6 |
| sphere | max |o_j| / h (%) | 70 | 67.3 | 74 | 64.7 | 78 |
| sphere | min |o_j| / h (%) | 11 | 6.9 | 12 | 2.8 | 13 |
| rosenbrock | ‖o‖ / ‖h‖ (%) | 48 | 46.6 | 53.3 | 45.2 | 58.7 |
| rosenbrock | max |o_j| / h (%) | 79.3 | 77.9 | 79.5 | 76.6 | 79.8 |
| rosenbrock | min |o_j| / h (%) | 14 | 8.8 | 14.1 | 3.6 | 14.2 |
| rastrigin | ‖o‖ / ‖h‖ (%) | 42.4 | 38.1 | 43.3 | 33.7 | 44.2 |
| rastrigin | max |o_j| / h (%) | 65.8 | 61 | 69.1 | 56.2 | 72.3 |
| rastrigin | min |o_j| / h (%) | 6.7 | 4.4 | 11 | 2.1 | 15.3 |
| ackley | ‖o‖ / ‖h‖ (%) | 44 | 41.3 | 50 | 38.7 | 56 |
| ackley | max |o_j| / h (%) | 78 | 74.6 | 78.5 | 71.2 | 79 |
| ackley | min |o_j| / h (%) | 5.7 | 4.6 | 6 | 3.6 | 6.2 |
| griewank | ‖o‖ / ‖h‖ (%) | 45 | 41.6 | 49.3 | 38.2 | 53.6 |
| griewank | max |o_j| / h (%) | 74.7 | 70.6 | 75.8 | 66.6 | 76.9 |
| griewank | min |o_j| / h (%) | 6.3 | 5.8 | 8.6 | 5.4 | 10.9 |

## Biais vers l'origine (Niu et al. 2019)

λ = <best_x − x*, −x*> / ||x*||² : fraction du segment x* → 0 parcourue par la solution finale (0 : sur l'optimum ; > 0 : du côté de l'origine ; non défini si x* = 0). À comparer à la ligne RS (recherche aléatoire, sans dynamique) : le domaine étant centré sur 0, λ > 0 est attendu même sans biais. Sur Rosenbrock, λ reflète surtout la vallée x_(j+1) ≈ x_j². Comparaison descriptive, post hoc (pas de test supplémentaire).

| fonction | algo | mediane_nondec | mediane_dec | echecs_nondec | echecs_dec | lambda_median_dec | lambda_median_dec_echecs | lambda_median_nondec | dist_origine_rel_dec | runs_dec_coord_piegee_0 | runs_nondec_coord_piegee_0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | GWO | 3.17e-11 | 2.58 | 0 | 3 | 0.00145 | 0.00145 | nan | 0.999 | 1 | 0 |
| sphere | GWO-10 | 6.00e-23 | 183 | 0 | 3 | 0.012 | 0.012 | nan | 0.993 | 0 | 0 |
| sphere | MP-3x10-sansmig | 3.09e-06 | 61.1 | 3 | 3 | 0.0105 | 0.0105 | nan | 0.991 | 0 | 0 |
| sphere | MP-3x10 | 1.62e-06 | 1.99 | 2 | 3 | 0.00128 | 0.00128 | nan | 0.999 | 0 | 0 |
| sphere | PSO | 0.0634 | 0.128 | 3 | 3 | 0.00113 | 0.00113 | nan | 0.999 | 0 | 0 |
| sphere | RS | 5.92e+03 | 8.81e+03 | 3 | 3 | 0.113 | 0.113 | nan | 1.08 | 0 | 0 |
| rosenbrock | GWO | 7.09 | 148 | 3 | 3 | 0.0838 | 0.0838 | 0.86 | 0.962 | 0 | 3 |
| rosenbrock | GWO-10 | 6.27 | 163 | 3 | 3 | 0.0676 | 0.0676 | 0.798 | 0.963 | 0 | 3 |
| rosenbrock | MP-3x10-sansmig | 8.13 | 722 | 3 | 3 | 0.166 | 0.166 | 0.934 | 0.927 | 0 | 3 |
| rosenbrock | MP-3x10 | 8.12 | 3.11e+03 | 3 | 3 | 0.153 | 0.153 | 0.935 | 0.945 | 0 | 3 |
| rosenbrock | PSO | 7.6 | 9.64 | 3 | 3 | -0.00148 | -0.00148 | 0.755 | 1.03 | 0 | 3 |
| rosenbrock | RS | 4.91e+06 | 8.16e+06 | 3 | 3 | 0.218 | 0.218 | 0.317 | 1.19 | 0 | 0 |
| rastrigin | GWO | 11.7 | 31.3 | 3 | 3 | 0.0979 | 0.0979 | nan | 0.991 | 0 | 0 |
| rastrigin | GWO-10 | 6.4 | 21.2 | 2 | 3 | 0.492 | 0.492 | nan | 0.649 | 0 | 0 |
| rastrigin | MP-3x10-sansmig | 6.72 | 33.4 | 3 | 3 | 0.459 | 0.459 | nan | 0.812 | 0 | 0 |
| rastrigin | MP-3x10 | 21.7 | 44.6 | 3 | 3 | 0.151 | 0.151 | nan | 1.06 | 1 | 0 |
| rastrigin | PSO | 10.4 | 15.6 | 3 | 3 | 0.0599 | 0.0599 | nan | 1.07 | 0 | 0 |
| rastrigin | RS | 78.7 | 81.3 | 3 | 3 | 0.0552 | 0.0552 | nan | 1.25 | 0 | 0 |
| ackley | GWO | 1.59e-06 | 1.41 | 0 | 3 | -0.00224 | -0.00224 | nan | 1 | 0 | 0 |
| ackley | GWO-10 | 4.90e-12 | 3.06 | 0 | 3 | 0.00607 | 0.00607 | nan | 0.995 | 1 | 0 |
| ackley | MP-3x10-sansmig | 8.32e-04 | 1.41 | 0 | 3 | 0.00179 | 0.00179 | nan | 0.998 | 0 | 0 |
| ackley | MP-3x10 | 4.32e-04 | 1.45 | 0 | 3 | -0.00171 | -0.00171 | nan | 1 | 0 | 0 |
| ackley | PSO | 0.19 | 0.0668 | 3 | 3 | 2.25e-04 | 2.25e-04 | nan | 1 | 0 | 0 |
| ackley | RS | 17.7 | 18.3 | 3 | 3 | 0.128 | 0.128 | nan | 1.12 | 0 | 0 |
| griewank | GWO | 0.0647 | 0.99 | 3 | 3 | 0.00361 | 0.00361 | nan | 0.997 | 0 | 0 |
| griewank | GWO-10 | 0.0728 | 0.911 | 2 | 3 | 0.00126 | 0.00126 | nan | 1 | 0 | 0 |
| griewank | MP-3x10-sansmig | 0.0651 | 1.11 | 3 | 3 | 0.00112 | 0.00112 | nan | 0.999 | 0 | 0 |
| griewank | MP-3x10 | 0.0466 | 0.909 | 3 | 3 | 0.00582 | 0.00582 | nan | 0.994 | 0 | 0 |
| griewank | PSO | 0.326 | 0.663 | 3 | 3 | -0.0014 | -0.0014 | nan | 1 | 0 | 0 |
| griewank | RS | 54.3 | 61.3 | 3 | 3 | 0.0296 | 0.0296 | nan | 1.13 | 0 | 0 |

<!-- ANALYSE MANUELLE : tout ce qui suit ce marqueur est conservé lors d'une régénération -->

(analyse à rédiger après lecture des résultats)
