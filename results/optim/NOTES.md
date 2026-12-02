# Phase 1 – Optimisation : GWO, multi-meutes, PSO, recherche aléatoire

**SYNTHÉTIQUE** : fonctions de test mathématiques. Ces résultats ne disent rien de vrais loups ; la hiérarchie alpha/beta/delta est une abstraction algorithmique (Mech 1999).

*Section générée automatiquement par `experiments/run_optim.py` à partir des CSV ; ne pas la modifier à la main.*

## Protocole (fixé avant l'exécution de la campagne)

- Dimension D = 10, budget = 100000 évaluations par run, identique pour tous les algorithmes (CEC 2005 : 10 000 x D ; Suganthan et al. 2005). Graines : 30 (0..29), aléa par `np.random.default_rng(seed)` uniquement.
- 5 fonctions (sphere, rosenbrock, rastrigin, ackley, griewank ; domaines de Mirjalili 2014) en versions non décalée et décalée = 10 problèmes. Décalage : optimum o ~ U(0.8 lb, 0.8 ub), tiré par `default_rng((graine, 20190, indice_fonction))`, flux distinct de celui des algorithmes, identique pour tous les algorithmes à graine égale, différent d'une graine à l'autre.
- Rosenbrock non décalée : optimum en (1,…,1), pas en 0 (rosen(0) = D - 1 = 9). Le biais vers l'origine y est mesuré par la position finale (λ ci-dessous), pas seulement par le score.
- Algorithmes (paramètres de la littérature, non réglés) : GWO (Mirjalili 2014, 30 loups, a linéaire 2 → 0) ; GWO-10 (meute de 10) ; MP-3x10 (3 meutes de 10, migration en anneau de 10 % toutes les 10 itérations) ; MP-3x10-sansmig (mêmes meutes, sans migration) ; PSO à constriction (Clerc & Kennedy 2002, χ = 0.72984, c1 = c2 = 2.05, 30 particules, gbest) ; RS (recherche aléatoire).
- Erreur = f(best_x) − f*. Pour les tests et les rangs, une erreur < 1e-8 vaut 0 (CEC 2005).
- **Seuil d'échec** (fixé avant les résultats) : erreur finale > 1e-6 pour sphere, > 1e-2 pour rosenbrock, rastrigin, ackley, griewank. Justification : niveaux de précision fixés de CEC 2005 (1e-6 pour les fonctions unimodales F1-F5, 1e-2 pour F6-F25, dont Rosenbrock décalée F6) ; ils sont externes à cette étude, donc non choisis au vu des résultats.
- **Modes d'échec** (règle fixée avant les résultats) : *stagnation* si l'erreur finale est ≥ 0.9 × l'erreur à mi-budget ; c'est une *convergence prématurée* si de plus la distance normalisée de la population à son guide est < 1e-3 à mi-budget (population déjà effondrée), sinon *stagnation (diversité conservée)* ; *progression lente* sinon (encore > 10 % de gain sur la 2e moitié). Pour les variantes GWO, « progression lente » ne signifie PAS « budget insuffisant » : a(t) est indexé sur le budget, la descente finale est programmée par a → 0.
- Statistiques : Friedman (blocs = graines) par problème pour le groupe principal (GWO, MP-3x10, PSO, RS) et pour l'ablation (GWO, GWO-10, MP-3x10-sansmig, MP-3x10), plus un Friedman sur les 10 problèmes (blocs = problèmes, valeur = médiane, Demšar 2006) par groupe ; Wilcoxon signé apparié par graine (zero_method = Pratt) sur les 6 paires du groupe principal et les 3 contrastes de l'ablation ; taille d'effet = corrélation rang-bisériale appariée (Kerby 2014 ; r < 0 : le premier algorithme a les plus petites erreurs). Holm local (par problème et par groupe) et Holm **global sur tous les tests de la campagne**, α = 0.05.

## Durées mesurées

- Ce fichier a été régénéré par `--reanalyse` depuis `runs_par_graine.csv` (aucun nouveau run). 1800 runs ; somme des durées des runs 6769 s, durée médiane d'un run 3.71 s (max 7.36 s). La durée murale de la campagne n'est pas stockée dans les CSV (voir l'analyse manuelle).

## Erreur finale : médiane [q25 ; q75] et échecs sur 30 graines

| probleme | algo | médiane [q25 ; q75] | min / max | échecs |
|---|---|---|---|---|
| sphere_nondec | GWO | 0 [0 ; 0] | 0 / 0 | 0/30 |
| sphere_nondec | GWO-10 | 0 [0 ; 0] | 0 / 0 | 0/30 |
| sphere_nondec | MP-3x10-sansmig | 8.24e-281 [1.74e-282 ; 1.34e-279] | 4.67e-286 / 2.07e-276 | 0/30 |
| sphere_nondec | MP-3x10 | 1.64e-310 [3.44e-311 ; 9.17e-309] | 5.37e-317 / 2.41e-304 | 0/30 |
| sphere_nondec | PSO | 1.58e-159 [1.47e-160 ; 1.49e-158] | 3.99e-166 / 1.14e-155 | 0/30 |
| sphere_nondec | RS | 3.13e+03 [2.8e+03 ; 3.65e+03] | 1.7e+03 / 4.04e+03 | 30/30 |
| rosenbrock_nondec | GWO | 6.2 [5.24 ; 6.25] | 3.98 / 8.94 | 30/30 |
| rosenbrock_nondec | GWO-10 | 6.22 [5.25 ; 6.24] | 4.9 / 8.3 | 30/30 |
| rosenbrock_nondec | MP-3x10-sansmig | 6.14 [5.65 ; 6.21] | 4.34 / 7.18 | 30/30 |
| rosenbrock_nondec | MP-3x10 | 5.61 [5.24 ; 6.21] | 4.71 / 7.2 | 30/30 |
| rosenbrock_nondec | PSO | 0.0147 [0.00534 ; 3.03] | 0.00106 / 5.56 | 18/30 |
| rosenbrock_nondec | RS | 9.78e+05 [5.96e+05 ; 1.45e+06] | 2.53e+05 / 2.77e+06 | 30/30 |
| rastrigin_nondec | GWO | 0 [0 ; 0] | 0 / 6.1 | 1/30 |
| rastrigin_nondec | GWO-10 | 0 [0 ; 0] | 0 / 3.13 | 1/30 |
| rastrigin_nondec | MP-3x10-sansmig | 8.97e-268 [1.25e-272 ; 2.02e-261] | 3.92e-280 / 2.73e-141 | 0/30 |
| rastrigin_nondec | MP-3x10 | 1.45e-283 [1.31e-300 ; 3.76e-257] | 9.98e-307 / 6.16 | 1/30 |
| rastrigin_nondec | PSO | 6.47 [4.23 ; 8.71] | 1.99 / 15.9 | 30/30 |
| rastrigin_nondec | RS | 58.1 [56 ; 62.1] | 46.7 / 69.1 | 30/30 |
| ackley_nondec | GWO | 3.55e-15 [3.55e-15 ; 3.55e-15] | 0 / 3.55e-15 | 0/30 |
| ackley_nondec | GWO-10 | 3.55e-15 [3.55e-15 ; 3.55e-15] | 0 / 3.55e-15 | 0/30 |
| ackley_nondec | MP-3x10-sansmig | 3.55e-15 [3.55e-15 ; 3.55e-15] | 0 / 3.55e-15 | 0/30 |
| ackley_nondec | MP-3x10 | 3.55e-15 [3.55e-15 ; 3.55e-15] | 0 / 3.55e-15 | 0/30 |
| ackley_nondec | PSO | 3.55e-15 [3.55e-15 ; 3.55e-15] | 0 / 1.16 | 3/30 |
| ackley_nondec | RS | 15.2 [14.8 ; 15.8] | 12.9 / 16.3 | 30/30 |
| griewank_nondec | GWO | 4.94e-324 [4.94e-324 ; 0.0125] | 0 / 0.0446 | 10/30 |
| griewank_nondec | GWO-10 | 0 [0 ; 0.0101] | 0 / 0.0467 | 8/30 |
| griewank_nondec | MP-3x10-sansmig | 1.97e-267 [1.35e-276 ; 1.17e-239] | 4.26e-285 / 0.0201 | 3/30 |
| griewank_nondec | MP-3x10 | 8.14e-277 [1.19e-303 ; 0.0101] | 1.33e-315 / 0.0557 | 9/30 |
| griewank_nondec | PSO | 0.0627 [0.0443 ; 0.0954] | 0.0246 / 0.187 | 30/30 |
| griewank_nondec | RS | 29.2 [26.2 ; 33.9] | 16.3 / 37.3 | 30/30 |
| sphere_dec | GWO | 0.189 [8.92e-04 ; 12.3] | 1.83e-04 / 143 | 30/30 |
| sphere_dec | GWO-10 | 6.03 [0.00685 ; 68.7] | 1.22e-04 / 910 | 30/30 |
| sphere_dec | MP-3x10-sansmig | 0.139 [0.00402 ; 0.687] | 4.07e-04 / 71.9 | 30/30 |
| sphere_dec | MP-3x10 | 0.00368 [4.68e-04 ; 5.05] | 2.04e-04 / 252 | 30/30 |
| sphere_dec | PSO | 0 [0 ; 0] | 0 / 0 | 0/30 |
| sphere_dec | RS | 2.88e+03 [2.5e+03 ; 3.23e+03] | 1.22e+03 / 4.14e+03 | 30/30 |
| rosenbrock_dec | GWO | 60.7 [9.95 ; 3.21e+03] | 4.17 / 7.28e+04 | 30/30 |
| rosenbrock_dec | GWO-10 | 25.9 [7.35 ; 2.86e+03] | 1.1 / 8.92e+04 | 30/30 |
| rosenbrock_dec | MP-3x10-sansmig | 14.1 [7.41 ; 84.8] | 1.59 / 2.37e+03 | 30/30 |
| rosenbrock_dec | MP-3x10 | 14.2 [8.37 ; 166] | 0.103 / 4.49e+03 | 30/30 |
| rosenbrock_dec | PSO | 0.0137 [0.0037 ; 0.0288] | 6.68e-04 / 1.32e+05 | 18/30 |
| rosenbrock_dec | RS | 7.47e+05 [4.50e+05 ; 1.10e+06] | 1.86e+05 / 2.72e+06 | 30/30 |
| rastrigin_dec | GWO | 9.92 [6.16 ; 13.9] | 0.998 / 27.3 | 30/30 |
| rastrigin_dec | GWO-10 | 13.5 [9.69 ; 16.9] | 2.99 / 39.8 | 30/30 |
| rastrigin_dec | MP-3x10-sansmig | 7.53 [5.97 ; 10.8] | 2.16 / 17.5 | 30/30 |
| rastrigin_dec | MP-3x10 | 7.32 [5.97 ; 11.2] | 2.01 / 19.4 | 30/30 |
| rastrigin_dec | PSO | 7.96 [4.97 ; 11.2] | 3.98 / 17.8 | 30/30 |
| rastrigin_dec | RS | 60.8 [53.9 ; 63.7] | 34.4 / 73.8 | 30/30 |
| ackley_dec | GWO | 0.677 [0.0139 ; 1.51] | 0.0043 / 7.64 | 26/30 |
| ackley_dec | GWO-10 | 2.98 [0.0435 ; 4.8] | 0.00418 / 14.9 | 26/30 |
| ackley_dec | MP-3x10-sansmig | 1.17 [0.0249 ; 2.37] | 0.0116 / 9.8 | 30/30 |
| ackley_dec | MP-3x10 | 0.897 [0.0181 ; 2.01] | 0.00822 / 3.71 | 29/30 |
| ackley_dec | PSO | 0 [0 ; 0] | 0 / 1.16 | 2/30 |
| ackley_dec | RS | 15.6 [14.8 ; 16] | 12.2 / 16.2 | 30/30 |
| griewank_dec | GWO | 0.551 [0.222 ; 0.741] | 0.0314 / 1.77 | 30/30 |
| griewank_dec | GWO-10 | 0.811 [0.495 ; 1.12] | 0.117 / 4.02 | 30/30 |
| griewank_dec | MP-3x10-sansmig | 0.478 [0.381 ; 0.597] | 0.117 / 0.986 | 30/30 |
| griewank_dec | MP-3x10 | 0.675 [0.564 ; 0.833] | 0.11 / 1.2 | 30/30 |
| griewank_dec | PSO | 0.0787 [0.0566 ; 0.103] | 0.0222 / 10.9 | 30/30 |
| griewank_dec | RS | 30 [23.7 ; 33] | 11.7 / 43.3 | 30/30 |

## Échecs par graine

Colonnes *post hoc* (définies après une première lecture des résultats, descriptives, sans effet sur les tests) : « coord. piégée en 0 » = au moins une coordonnée de best_x avec |x_j| < 1e-3 (ub − lb) alors que |x*_j| > 1e-2 (ub − lb) ; « coord. au bord » = au moins une coordonnée à moins de 1e-9 (ub − lb) d'une borne.

| problème | algo | échecs | graines en échec | conv. prématurée | stagnation (div.) | progression lente | erreur médiane des échecs | dont coord. piégée en 0 (post hoc) | dont coord. au bord (post hoc) |
|---|---|---|---|---|---|---|---|---|---|
| sphere_nondec | GWO | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | GWO-10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | MP-3x10-sansmig | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | MP-3x10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | PSO | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_nondec | RS | 30 | toutes | 0 | 20 | 10 | 3.13e+03 | 0 | 0 |
| rosenbrock_nondec | GWO | 30 | toutes | 0 | 26 | 4 | 6.2 | 30 | 0 |
| rosenbrock_nondec | GWO-10 | 30 | toutes | 0 | 24 | 6 | 6.22 | 30 | 0 |
| rosenbrock_nondec | MP-3x10-sansmig | 30 | toutes | 0 | 21 | 9 | 6.14 | 30 | 0 |
| rosenbrock_nondec | MP-3x10 | 30 | toutes | 0 | 20 | 10 | 5.61 | 30 | 0 |
| rosenbrock_nondec | PSO | 18 | 3 5 6 7 10 11 12 13 14 17 18 19 22 23 24 25 26 29 | 0 | 4 | 14 | 0.079 | 0 | 0 |
| rosenbrock_nondec | RS | 30 | toutes | 0 | 21 | 9 | 9.78e+05 | 1 | 0 |
| rastrigin_nondec | GWO | 1 | 25 | 0 | 0 | 1 | 6.1 | 0 | 0 |
| rastrigin_nondec | GWO-10 | 1 | 28 | 0 | 1 | 0 | 3.13 | 0 | 0 |
| rastrigin_nondec | MP-3x10-sansmig | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| rastrigin_nondec | MP-3x10 | 1 | 16 | 0 | 0 | 1 | 6.16 | 0 | 0 |
| rastrigin_nondec | PSO | 30 | toutes | 29 | 1 | 0 | 6.47 | 0 | 0 |
| rastrigin_nondec | RS | 30 | toutes | 0 | 28 | 2 | 58.1 | 0 | 0 |
| ackley_nondec | GWO | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | GWO-10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | MP-3x10-sansmig | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | MP-3x10 | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| ackley_nondec | PSO | 3 | 11 17 26 | 3 | 0 | 0 | 1.16 | 0 | 0 |
| ackley_nondec | RS | 30 | toutes | 0 | 27 | 3 | 15.2 | 0 | 0 |
| griewank_nondec | GWO | 10 | 2 8 10 14 15 16 23 25 26 29 | 2 | 7 | 1 | 0.0211 | 0 | 0 |
| griewank_nondec | GWO-10 | 8 | 5 8 12 13 18 20 23 26 | 3 | 3 | 2 | 0.0199 | 0 | 0 |
| griewank_nondec | MP-3x10-sansmig | 3 | 2 9 23 | 0 | 3 | 0 | 0.0152 | 0 | 0 |
| griewank_nondec | MP-3x10 | 9 | 0 6 11 19 24 26 27 28 29 | 0 | 8 | 1 | 0.0199 | 0 | 0 |
| griewank_nondec | PSO | 30 | toutes | 26 | 2 | 2 | 0.0627 | 0 | 0 |
| griewank_nondec | RS | 30 | toutes | 0 | 20 | 10 | 29.2 | 0 | 0 |
| sphere_dec | GWO | 30 | toutes | 0 | 0 | 30 | 0.189 | 5 | 0 |
| sphere_dec | GWO-10 | 30 | toutes | 0 | 2 | 28 | 6.03 | 9 | 0 |
| sphere_dec | MP-3x10-sansmig | 30 | toutes | 0 | 0 | 30 | 0.139 | 3 | 0 |
| sphere_dec | MP-3x10 | 30 | toutes | 0 | 2 | 28 | 0.00368 | 2 | 0 |
| sphere_dec | PSO | 0 | - | 0 | 0 | 0 | nan | 0 | 0 |
| sphere_dec | RS | 30 | toutes | 0 | 12 | 18 | 2.88e+03 | 0 | 0 |
| rosenbrock_dec | GWO | 30 | toutes | 0 | 1 | 29 | 60.7 | 8 | 1 |
| rosenbrock_dec | GWO-10 | 30 | toutes | 0 | 3 | 27 | 25.9 | 10 | 1 |
| rosenbrock_dec | MP-3x10-sansmig | 30 | toutes | 0 | 0 | 30 | 14.1 | 4 | 1 |
| rosenbrock_dec | MP-3x10 | 30 | toutes | 0 | 0 | 30 | 14.2 | 3 | 1 |
| rosenbrock_dec | PSO | 18 | 0 1 2 3 4 5 8 11 13 16 17 19 20 23 24 26 28 29 | 1 | 4 | 13 | 0.0265 | 0 | 2 |
| rosenbrock_dec | RS | 30 | toutes | 0 | 19 | 11 | 7.47e+05 | 0 | 0 |
| rastrigin_dec | GWO | 30 | toutes | 0 | 4 | 26 | 9.92 | 1 | 0 |
| rastrigin_dec | GWO-10 | 30 | toutes | 0 | 3 | 27 | 13.5 | 3 | 1 |
| rastrigin_dec | MP-3x10-sansmig | 30 | toutes | 0 | 1 | 29 | 7.53 | 2 | 0 |
| rastrigin_dec | MP-3x10 | 30 | toutes | 0 | 2 | 28 | 7.32 | 1 | 0 |
| rastrigin_dec | PSO | 30 | toutes | 30 | 0 | 0 | 7.96 | 0 | 4 |
| rastrigin_dec | RS | 30 | toutes | 0 | 21 | 9 | 60.8 | 2 | 0 |
| ackley_dec | GWO | 26 | 0 1 2 3 4 7 9 10 11 12 13 14 15 16 17 18 19 21 22 23 24 25 26 27 28 29 | 0 | 0 | 26 | 1.16 | 3 | 0 |
| ackley_dec | GWO-10 | 26 | 1 2 3 4 5 7 8 9 10 11 12 14 15 16 18 19 20 21 22 23 24 25 26 27 28 29 | 0 | 5 | 21 | 3.37 | 10 | 0 |
| ackley_dec | MP-3x10-sansmig | 30 | toutes | 0 | 1 | 29 | 1.17 | 4 | 0 |
| ackley_dec | MP-3x10 | 29 | 0 1 2 3 4 5 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 | 0 | 0 | 29 | 1.17 | 2 | 0 |
| ackley_dec | PSO | 2 | 4 12 | 2 | 0 | 0 | 1.16 | 0 | 0 |
| ackley_dec | RS | 30 | toutes | 0 | 28 | 2 | 15.6 | 0 | 0 |
| griewank_dec | GWO | 30 | toutes | 0 | 0 | 30 | 0.551 | 5 | 0 |
| griewank_dec | GWO-10 | 30 | toutes | 0 | 0 | 30 | 0.811 | 6 | 0 |
| griewank_dec | MP-3x10-sansmig | 30 | toutes | 0 | 0 | 30 | 0.478 | 2 | 0 |
| griewank_dec | MP-3x10 | 30 | toutes | 0 | 0 | 30 | 0.675 | 1 | 0 |
| griewank_dec | PSO | 30 | toutes | 26 | 2 | 2 | 0.0787 | 0 | 0 |
| griewank_dec | RS | 30 | toutes | 0 | 20 | 10 | 30 | 0 | 0 |

## Comparaisons principales (40 Wilcoxon, Holm sur 40)

**Honnêteté sur le statut de cette famille** : ces 4 comparaisons × 10 problèmes figuraient au plan initial, mais la famille de 40 tests a été DÉSIGNÉE comme principale APRÈS avoir vu les résultats de la campagne (à la demande de la relecture). Ce n'est donc pas un plan pré-enregistré. Wilcoxon signé apparié par graine (Pratt) sur l'erreur avec plancher 1e-8 ; Holm sur ces 40 tests seulement. Sens de la taille d'effet : r = rang-bisériale de d = erreur(a) − erreur(b) ; **r < 0 : a meilleur**, r > 0 : b meilleur. Fichier : `comparaisons_principales.csv`.

| comparaison | probleme | p | p_holm40 | rang_biserial | mediane_diff_a_moins_b | graines a / b / égal | conclusion |
|---|---|---|---|---|---|---|---|
| GWO vs PSO | sphere_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| GWO vs PSO | rosenbrock_nondec | 3.73e-09 | 1.42e-07 | 0.996 | 5.93 | 1 / 29 / 0 | PSO meilleur |
| GWO vs PSO | rastrigin_nondec | 1.71e-06 | 6.14e-05 | -1 | -5.97 | 30 / 0 / 0 | GWO meilleur |
| GWO vs PSO | ackley_nondec | 0.0833 | 1 | -1 | 0 | 3 / 0 / 27 | pas de différence démontrée |
| GWO vs PSO | griewank_nondec | 9.31e-09 | 3.45e-07 | -0.987 | -0.0589 | 28 / 2 / 0 | GWO meilleur |
| GWO vs PSO | sphere_dec | 1.86e-09 | 7.45e-08 | 1 | 0.189 | 0 / 30 / 0 | PSO meilleur |
| GWO vs PSO | rosenbrock_dec | 7.99e-06 | 2.80e-04 | 0.849 | 60.7 | 2 / 28 / 0 | PSO meilleur |
| GWO vs PSO | rastrigin_dec | 0.205 | 1 | 0.269 | 2.2 | 12 / 18 / 0 | pas de différence démontrée |
| GWO vs PSO | ackley_dec | 1.86e-09 | 7.45e-08 | 1 | 0.254 | 0 / 30 / 0 | PSO meilleur |
| GWO vs PSO | griewank_dec | 2.08e-05 | 7.07e-04 | 0.819 | 0.481 | 4 / 26 / 0 | PSO meilleur |
| MP-3x10 vs GWO | sphere_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| MP-3x10 vs GWO | rosenbrock_nondec | 0.114 | 1 | -0.333 | -0.447 | 21 / 9 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rastrigin_nondec | 0.981 | 1 | 0.333 | 0 | 1 / 1 / 28 | pas de différence démontrée |
| MP-3x10 vs GWO | ackley_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| MP-3x10 vs GWO | griewank_nondec | 0.547 | 1 | -0.126 | 0 | 11 / 8 / 11 | pas de différence démontrée |
| MP-3x10 vs GWO | sphere_dec | 0.339 | 1 | -0.204 | -3.21e-04 | 20 / 10 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rosenbrock_dec | 0.0767 | 1 | -0.372 | -5.84 | 18 / 12 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | rastrigin_dec | 0.164 | 1 | -0.295 | -1.25 | 18 / 12 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | ackley_dec | 0.824 | 1 | 0.0495 | 0.00379 | 14 / 16 / 0 | pas de différence démontrée |
| MP-3x10 vs GWO | griewank_dec | 0.237 | 1 | 0.252 | 0.0888 | 13 / 17 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | sphere_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rosenbrock_nondec | 0.349 | 1 | -0.2 | -0.109 | 19 / 11 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rastrigin_nondec | 0.317 | 1 | 1 | 0 | 0 / 1 / 29 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | ackley_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | griewank_nondec | 0.0762 | 1 | 0.564 | 0 | 3 / 9 / 18 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | sphere_dec | 0.746 | 1 | 0.071 | -8.87e-04 | 18 / 12 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rosenbrock_dec | 0.935 | 1 | -0.0194 | 0.335 | 14 / 16 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | rastrigin_dec | 0.839 | 1 | 0.0452 | 0.00827 | 15 / 15 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | ackley_dec | 0.715 | 1 | -0.0796 | -0.00446 | 17 / 13 / 0 | pas de différence démontrée |
| MP-3x10 vs MP-3x10-sansmig | griewank_dec | 7.30e-04 | 0.0241 | 0.677 | 0.2 | 5 / 25 / 0 | MP-3x10-sansmig meilleur |
| GWO-10 vs GWO | sphere_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| GWO-10 vs GWO | rosenbrock_nondec | 0.792 | 1 | 0.0581 | 0.005 | 12 / 18 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | rastrigin_nondec | 0.981 | 1 | -0.333 | 0 | 1 / 1 / 28 | pas de différence démontrée |
| GWO-10 vs GWO | ackley_nondec | 1 | 1 | 0 | 0 | 0 / 0 / 30 | pas de différence démontrée |
| GWO-10 vs GWO | griewank_nondec | 0.747 | 1 | -0.111 | 0 | 9 / 8 / 13 | pas de différence démontrée |
| GWO-10 vs GWO | sphere_dec | 0.221 | 1 | 0.26 | 0.269 | 14 / 16 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | rosenbrock_dec | 0.903 | 1 | -0.028 | -1.03 | 15 / 15 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | rastrigin_dec | 0.00871 | 0.27 | 0.54 | 2.72 | 8 / 22 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | ackley_dec | 0.00277 | 0.0885 | 0.609 | 1.26 | 9 / 21 / 0 | pas de différence démontrée |
| GWO-10 vs GWO | griewank_dec | 0.0137 | 0.41 | 0.51 | 0.221 | 9 / 21 / 0 | pas de différence démontrée |

- Significatifs après Holm(40) : 8 sur 40.

## Tests statistiques EXPLORATOIRES (112 tests)

Tout ce qui suit (Friedman, comparaisons contre RS, autres paires, Holm local et global sur 112) est **exploratoire** : à lire comme une description, pas comme une confirmation.

- **Nombre total de tests réalisés : 112** (22 Friedman + 90 Wilcoxon).
- Significatifs à α = 0.05 : 66 sans correction, 62 après Holm local, **57 après Holm global**.
- Parmi les 57 tests qui survivent à Holm global : 30 Wilcoxon opposent un algorithme à RS (triviaux) et 11 Friedman du groupe principal, qui contient RS et en est largement porté ; restent 15 Wilcoxon informatifs (14 PSO contre GWO ou MP-3x10, 1 de l'ablation) et 1 Friedman d'ablation.
- Tests significatifs après Holm local mais PLUS après Holm global : 5.

| probleme | groupe | label | p | p_holm_local | p_holm_global |
|---|---|---|---|---|---|
| griewank_dec | ablation | Friedman ablation (GWO, GWO-10, MP-3x10-sansmig, MP-3x10) | 0.00145 | 0.00435 | 0.0797 |
| (tous) | ablation | Friedman ablation sur les 10 problèmes | 0.0141 | 0.0141 | 0.719 |
| rastrigin_dec | ablation | GWO-10 vs GWO | 0.00871 | 0.0261 | 0.461 |
| ackley_dec | ablation | GWO-10 vs GWO | 0.00277 | 0.0111 | 0.149 |
| griewank_dec | ablation | GWO-10 vs GWO | 0.0137 | 0.0273 | 0.71 |


### Friedman

| probleme | groupe | stat | p | rang_moyen_GWO | rang_moyen_MP-3x10 | rang_moyen_PSO | rang_moyen_RS | rang_moyen_GWO-10 | rang_moyen_MP-3x10-sansmig |
|---|---|---|---|---|---|---|---|---|---|
| sphere_nondec | principal | 90 | 2.19e-19 | 2 | 2 | 2 | 4 | nan | nan |
| rosenbrock_nondec | principal | 80.4 | 2.47e-17 | 2.67 | 2.3 | 1.03 | 4 | nan | nan |
| rastrigin_nondec | principal | 89.3 | 3.04e-19 | 1.5 | 1.5 | 3 | 4 | nan | nan |
| ackley_nondec | principal | 86.1 | 1.48e-18 | 1.95 | 1.95 | 2.1 | 4 | nan | nan |
| griewank_nondec | principal | 80.7 | 2.14e-17 | 1.62 | 1.45 | 2.93 | 4 | nan | nan |
| sphere_dec | principal | 82 | 1.14e-17 | 2.67 | 2.33 | 1 | 4 | nan | nan |
| rosenbrock_dec | principal | 74.6 | 4.33e-16 | 2.53 | 2.33 | 1.13 | 4 | nan | nan |
| rastrigin_dec | principal | 55.2 | 6.10e-12 | 2.2 | 1.97 | 1.83 | 4 | nan | nan |
| ackley_dec | principal | 81 | 1.84e-17 | 2.47 | 2.53 | 1 | 4 | nan | nan |
| griewank_dec | principal | 73.2 | 8.64e-16 | 2.3 | 2.53 | 1.17 | 4 | nan | nan |
| (tous, médianes) | principal | 21.2 | 9.57e-05 | 2.3 | 2 | 1.7 | 4 | nan | nan |
| sphere_nondec | ablation | 0 | 1 | 2.5 | 2.5 | nan | nan | 2.5 | 2.5 |
| rosenbrock_nondec | ablation | 9.16 | 0.0272 | 2.73 | 1.97 | nan | nan | 2.9 | 2.4 |
| rastrigin_nondec | ablation | 1 | 0.801 | 2.52 | 2.52 | nan | nan | 2.52 | 2.45 |
| ackley_nondec | ablation | 0 | 1 | 2.5 | 2.5 | nan | nan | 2.5 | 2.5 |
| griewank_nondec | ablation | 5.12 | 0.163 | 2.7 | 2.53 | nan | nan | 2.6 | 2.17 |
| sphere_dec | ablation | 5.2 | 0.158 | 2.6 | 2.07 | nan | nan | 2.8 | 2.53 |
| rosenbrock_dec | ablation | 2.8 | 0.423 | 2.73 | 2.47 | nan | nan | 2.6 | 2.2 |
| rastrigin_dec | ablation | 16.5 | 8.87e-04 | 2.53 | 2.17 | nan | nan | 3.27 | 2.03 |
| ackley_dec | ablation | 7.84 | 0.0494 | 2.1 | 2.3 | nan | nan | 2.97 | 2.63 |
| griewank_dec | ablation | 15.5 | 0.00145 | 2.3 | 2.93 | nan | nan | 2.93 | 1.83 |
| (tous, médianes) | ablation | 10.6 | 0.0141 | 2.6 | 2 | nan | nan | 3.3 | 2.1 |

### Wilcoxon (p brute, Holm global, taille d'effet)

| probleme | groupe | label | p | p_holm_global | sig_global | rang_biserial | frac_a_meilleur |
|---|---|---|---|---|---|---|---|
| sphere_nondec | principal | GWO vs MP-3x10 | 1 | 1 | False | 0 | 0 |
| sphere_nondec | principal | GWO vs PSO | 1 | 1 | False | 0 | 0 |
| sphere_nondec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| sphere_nondec | principal | MP-3x10 vs PSO | 1 | 1 | False | 0 | 0 |
| sphere_nondec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| sphere_nondec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| sphere_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 1 | 1 | False | 0 | 0 |
| sphere_nondec | ablation | MP-3x10-sansmig vs GWO | 1 | 1 | False | 0 | 0 |
| sphere_nondec | ablation | GWO-10 vs GWO | 1 | 1 | False | 0 | 0 |
| rosenbrock_nondec | principal | GWO vs MP-3x10 | 0.114 | 1 | False | 0.333 | 0.3 |
| rosenbrock_nondec | principal | GWO vs PSO | 3.73e-09 | 2.46e-07 | True | 0.996 | 0.0333 |
| rosenbrock_nondec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rosenbrock_nondec | principal | MP-3x10 vs PSO | 1.86e-09 | 1.90e-07 | True | 1 | 0 |
| rosenbrock_nondec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rosenbrock_nondec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rosenbrock_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.349 | 1 | False | -0.2 | 0.633 |
| rosenbrock_nondec | ablation | MP-3x10-sansmig vs GWO | 0.191 | 1 | False | -0.277 | 0.633 |
| rosenbrock_nondec | ablation | GWO-10 vs GWO | 0.792 | 1 | False | 0.0581 | 0.4 |
| rastrigin_nondec | principal | GWO vs MP-3x10 | 0.981 | 1 | False | -0.333 | 0.0333 |
| rastrigin_nondec | principal | GWO vs PSO | 1.71e-06 | 1.09e-04 | True | -1 | 1 |
| rastrigin_nondec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rastrigin_nondec | principal | MP-3x10 vs PSO | 1.71e-06 | 1.09e-04 | True | -1 | 1 |
| rastrigin_nondec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rastrigin_nondec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rastrigin_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.317 | 1 | False | 1 | 0 |
| rastrigin_nondec | ablation | MP-3x10-sansmig vs GWO | 0.317 | 1 | False | -1 | 0.0333 |
| rastrigin_nondec | ablation | GWO-10 vs GWO | 0.981 | 1 | False | -0.333 | 0.0333 |
| ackley_nondec | principal | GWO vs MP-3x10 | 1 | 1 | False | 0 | 0 |
| ackley_nondec | principal | GWO vs PSO | 0.0833 | 1 | False | -1 | 0.1 |
| ackley_nondec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| ackley_nondec | principal | MP-3x10 vs PSO | 0.0833 | 1 | False | -1 | 0.1 |
| ackley_nondec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| ackley_nondec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| ackley_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 1 | 1 | False | 0 | 0 |
| ackley_nondec | ablation | MP-3x10-sansmig vs GWO | 1 | 1 | False | 0 | 0 |
| ackley_nondec | ablation | GWO-10 vs GWO | 1 | 1 | False | 0 | 0 |
| griewank_nondec | principal | GWO vs MP-3x10 | 0.547 | 1 | False | 0.126 | 0.267 |
| griewank_nondec | principal | GWO vs PSO | 9.31e-09 | 6.05e-07 | True | -0.987 | 0.933 |
| griewank_nondec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_nondec | principal | MP-3x10 vs PSO | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_nondec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_nondec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_nondec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.0762 | 1 | False | 0.564 | 0.1 |
| griewank_nondec | ablation | MP-3x10-sansmig vs GWO | 0.0229 | 1 | False | -0.714 | 0.367 |
| griewank_nondec | ablation | GWO-10 vs GWO | 0.747 | 1 | False | -0.111 | 0.3 |
| sphere_dec | principal | GWO vs MP-3x10 | 0.339 | 1 | False | 0.204 | 0.333 |
| sphere_dec | principal | GWO vs PSO | 1.86e-09 | 1.90e-07 | True | 1 | 0 |
| sphere_dec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| sphere_dec | principal | MP-3x10 vs PSO | 1.86e-09 | 1.90e-07 | True | 1 | 0 |
| sphere_dec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| sphere_dec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| sphere_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.746 | 1 | False | 0.071 | 0.6 |
| sphere_dec | ablation | MP-3x10-sansmig vs GWO | 0.382 | 1 | False | -0.187 | 0.467 |
| sphere_dec | ablation | GWO-10 vs GWO | 0.221 | 1 | False | 0.26 | 0.467 |
| rosenbrock_dec | principal | GWO vs MP-3x10 | 0.0767 | 1 | False | 0.372 | 0.4 |
| rosenbrock_dec | principal | GWO vs PSO | 7.99e-06 | 4.88e-04 | True | 0.849 | 0.0667 |
| rosenbrock_dec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rosenbrock_dec | principal | MP-3x10 vs PSO | 3.05e-05 | 0.0018 | True | 0.806 | 0.0667 |
| rosenbrock_dec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rosenbrock_dec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rosenbrock_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.935 | 1 | False | -0.0194 | 0.467 |
| rosenbrock_dec | ablation | MP-3x10-sansmig vs GWO | 0.0208 | 1 | False | -0.48 | 0.633 |
| rosenbrock_dec | ablation | GWO-10 vs GWO | 0.903 | 1 | False | -0.028 | 0.5 |
| rastrigin_dec | principal | GWO vs MP-3x10 | 0.164 | 1 | False | 0.295 | 0.4 |
| rastrigin_dec | principal | GWO vs PSO | 0.205 | 1 | False | 0.269 | 0.4 |
| rastrigin_dec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rastrigin_dec | principal | MP-3x10 vs PSO | 0.777 | 1 | False | 0.0624 | 0.433 |
| rastrigin_dec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rastrigin_dec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| rastrigin_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.839 | 1 | False | 0.0452 | 0.5 |
| rastrigin_dec | ablation | MP-3x10-sansmig vs GWO | 0.177 | 1 | False | -0.286 | 0.667 |
| rastrigin_dec | ablation | GWO-10 vs GWO | 0.00871 | 0.461 | False | 0.54 | 0.267 |
| ackley_dec | principal | GWO vs MP-3x10 | 0.824 | 1 | False | -0.0495 | 0.533 |
| ackley_dec | principal | GWO vs PSO | 1.86e-09 | 1.90e-07 | True | 1 | 0 |
| ackley_dec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| ackley_dec | principal | MP-3x10 vs PSO | 1.86e-09 | 1.90e-07 | True | 1 | 0 |
| ackley_dec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| ackley_dec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| ackley_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 0.715 | 1 | False | -0.0796 | 0.567 |
| ackley_dec | ablation | MP-3x10-sansmig vs GWO | 0.271 | 1 | False | 0.234 | 0.333 |
| ackley_dec | ablation | GWO-10 vs GWO | 0.00277 | 0.149 | False | 0.609 | 0.3 |
| griewank_dec | principal | GWO vs MP-3x10 | 0.237 | 1 | False | -0.252 | 0.567 |
| griewank_dec | principal | GWO vs PSO | 2.08e-05 | 0.00125 | True | 0.819 | 0.133 |
| griewank_dec | principal | GWO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_dec | principal | MP-3x10 vs PSO | 3.79e-06 | 2.35e-04 | True | 0.871 | 0.0333 |
| griewank_dec | principal | MP-3x10 vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_dec | principal | PSO vs RS | 1.86e-09 | 1.90e-07 | True | -1 | 1 |
| griewank_dec | ablation | MP-3x10 vs MP-3x10-sansmig | 7.30e-04 | 0.0416 | True | 0.677 | 0.167 |
| griewank_dec | ablation | MP-3x10-sansmig vs GWO | 0.516 | 1 | False | -0.14 | 0.567 |
| griewank_dec | ablation | GWO-10 vs GWO | 0.0137 | 0.71 | False | 0.51 | 0.3 |

## Ablation du multi-meutes

- **MP-3x10 vs MP-3x10-sansmig** (effet de la migration (meutes de 10, itérations égales)) : MP-3x10 significativement meilleur (Holm global) sur 0 problème(s) [] ; significativement pire sur 1 ['griewank_dec'] ; non significatif sur 9.
- **MP-3x10-sansmig vs GWO** (1 meute de 30 vs 3 meutes indépendantes de 10 (itérations égales)) : MP-3x10-sansmig significativement meilleur (Holm global) sur 0 problème(s) [] ; significativement pire sur 0 [] ; non significatif sur 10.
- **GWO-10 vs GWO** (taille de meute 10 vs 30 (budget égal, 3x plus d'itérations pour GWO-10)) : GWO-10 significativement meilleur (Holm global) sur 0 problème(s) [] ; significativement pire sur 0 [] ; non significatif sur 10.

## Amplitude des décalages de la campagne (`shifts.csv`)

Recalculés depuis `benchmarks.py` (aucun run). Pour chaque (fonction, graine) : norme ‖o‖₂ en % de la norme du vecteur des demi-largeurs (√D × demi-largeur), et max_j |o_j| en % de la demi-largeur. Rappel : o_j ~ U(−0,8 h, 0,8 h), donc ‖o‖ / ‖h‖ ≈ 0,8 / √3 ≈ 46 % en moyenne. Dans le diagnostic `diagnostic_decalage/`, toutes les coordonnées ont |o_j| = niveau × h : la norme ET le max valent exactement le niveau (0 %, 10 %, 25 %, 50 %, 75 %, 90 %).

| fonction | mesure | médiane | q25 | q75 | min | max |
|---|---|---|---|---|---|---|
| sphere | ‖o‖ / ‖h‖ (%) | 43.5 | 39.4 | 46.5 | 22.8 | 54.3 |
| sphere | max |o_j| / h (%) | 71.3 | 68.3 | 78.1 | 37.9 | 79.7 |
| sphere | min |o_j| / h (%) | 7 | 2.9 | 10.7 | 0.2 | 16.4 |
| rosenbrock | ‖o‖ / ‖h‖ (%) | 46.8 | 42 | 54.1 | 31.1 | 58.7 |
| rosenbrock | max |o_j| / h (%) | 76.7 | 69.8 | 79.1 | 46.6 | 80 |
| rosenbrock | min |o_j| / h (%) | 6.7 | 2.6 | 12.9 | 0.2 | 29.8 |
| rastrigin | ‖o‖ / ‖h‖ (%) | 42.7 | 39.4 | 47.5 | 33.7 | 55.7 |
| rastrigin | max |o_j| / h (%) | 71.9 | 66.8 | 75.4 | 56.2 | 79.4 |
| rastrigin | min |o_j| / h (%) | 4.5 | 2.1 | 6.8 | 0.4 | 31 |
| ackley | ‖o‖ / ‖h‖ (%) | 45 | 41.2 | 51.7 | 34.4 | 57.7 |
| ackley | max |o_j| / h (%) | 75.4 | 71.2 | 78.7 | 53.2 | 79.9 |
| ackley | min |o_j| / h (%) | 5.4 | 3.1 | 10.5 | 0.1 | 29.4 |
| griewank | ‖o‖ / ‖h‖ (%) | 45.7 | 42 | 51.9 | 32.1 | 57 |
| griewank | max |o_j| / h (%) | 74.9 | 68.8 | 77.4 | 54.7 | 79.4 |
| griewank | min |o_j| / h (%) | 4.4 | 2.3 | 10.8 | 0.2 | 27.6 |

## Biais vers l'origine (Niu et al. 2019)

λ = <best_x − x*, −x*> / ||x*||² : fraction du segment x* → 0 parcourue par la solution finale (0 : sur l'optimum ; > 0 : du côté de l'origine ; non défini si x* = 0). À comparer à la ligne RS (recherche aléatoire, sans dynamique) : le domaine étant centré sur 0, λ > 0 est attendu même sans biais. Sur Rosenbrock, λ reflète surtout la vallée x_(j+1) ≈ x_j². Comparaison descriptive, post hoc (pas de test supplémentaire).

| fonction | algo | mediane_nondec | mediane_dec | echecs_nondec | echecs_dec | lambda_median_dec | lambda_median_dec_echecs | lambda_median_nondec | dist_origine_rel_dec | runs_dec_coord_piegee_0 | runs_nondec_coord_piegee_0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | GWO | 0 | 0.189 | 0 | 30 | 3.70e-05 | 3.70e-05 | nan | 1 | 5 | 0 |
| sphere | GWO-10 | 0 | 6.03 | 0 | 30 | 3.66e-04 | 3.66e-04 | nan | 1 | 9 | 0 |
| sphere | MP-3x10-sansmig | 8.24e-281 | 0.139 | 0 | 30 | 5.18e-05 | 5.18e-05 | nan | 1 | 3 | 0 |
| sphere | MP-3x10 | 1.64e-310 | 0.00368 | 0 | 30 | 7.36e-05 | 7.36e-05 | nan | 1 | 2 | 0 |
| sphere | PSO | 1.58e-159 | 0 | 0 | 0 | 0 | nan | nan | 1 | 0 | 0 |
| sphere | RS | 3.13e+03 | 2.88e+03 | 30 | 30 | 0.0162 | 0.0162 | nan | 1.05 | 0 | 0 |
| rosenbrock | GWO | 6.2 | 60.7 | 30 | 30 | 0.0141 | 0.0141 | 0.779 | 0.995 | 8 | 30 |
| rosenbrock | GWO-10 | 6.22 | 25.9 | 30 | 30 | 0.0119 | 0.0119 | 0.781 | 0.994 | 10 | 30 |
| rosenbrock | MP-3x10-sansmig | 6.14 | 14.1 | 30 | 30 | 0.0118 | 0.0118 | 0.776 | 0.996 | 4 | 30 |
| rosenbrock | MP-3x10 | 5.61 | 14.2 | 30 | 30 | 0.00328 | 0.00328 | 0.74 | 1 | 3 | 30 |
| rosenbrock | PSO | 0.0147 | 0.0137 | 18 | 18 | -7.14e-05 | 4.66e-04 | 0.0363 | 1 | 0 | 0 |
| rosenbrock | RS | 9.78e+05 | 7.47e+05 | 30 | 30 | 0.0592 | 0.0592 | -0.283 | 1.07 | 0 | 1 |
| rastrigin | GWO | 0 | 9.92 | 1 | 30 | 0.179 | 0.179 | nan | 0.905 | 1 | 0 |
| rastrigin | GWO-10 | 0 | 13.5 | 1 | 30 | 0.215 | 0.215 | nan | 0.885 | 3 | 0 |
| rastrigin | MP-3x10-sansmig | 8.97e-268 | 7.53 | 0 | 30 | 0.135 | 0.135 | nan | 0.931 | 2 | 0 |
| rastrigin | MP-3x10 | 1.45e-283 | 7.32 | 1 | 30 | 0.137 | 0.137 | nan | 0.938 | 1 | 0 |
| rastrigin | PSO | 6.47 | 7.96 | 30 | 30 | -0.0366 | -0.0366 | nan | 1.1 | 0 | 0 |
| rastrigin | RS | 58.1 | 60.8 | 30 | 30 | 0.125 | 0.125 | nan | 1.11 | 2 | 0 |
| ackley | GWO | 3.55e-15 | 0.677 | 0 | 26 | 8.40e-05 | 2.87e-04 | nan | 1 | 3 | 0 |
| ackley | GWO-10 | 3.55e-15 | 2.98 | 0 | 26 | 0.00175 | 0.00272 | nan | 1 | 10 | 0 |
| ackley | MP-3x10-sansmig | 3.55e-15 | 1.17 | 0 | 30 | 1.28e-05 | 1.28e-05 | nan | 1 | 4 | 0 |
| ackley | MP-3x10 | 3.55e-15 | 0.897 | 0 | 29 | 5.83e-05 | 5.89e-05 | nan | 1 | 2 | 0 |
| ackley | PSO | 3.55e-15 | 0 | 3 | 2 | -6.96e-21 | -0.00634 | nan | 1 | 0 | 0 |
| ackley | RS | 15.2 | 15.6 | 30 | 30 | 0.0434 | 0.0434 | nan | 1.02 | 0 | 0 |
| griewank | GWO | 4.94e-324 | 0.551 | 10 | 30 | -0.00106 | -0.00106 | nan | 1 | 5 | 0 |
| griewank | GWO-10 | 0 | 0.811 | 8 | 30 | 0.00238 | 0.00238 | nan | 0.999 | 6 | 0 |
| griewank | MP-3x10-sansmig | 1.97e-267 | 0.478 | 3 | 30 | 9.82e-04 | 9.82e-04 | nan | 1 | 2 | 0 |
| griewank | MP-3x10 | 8.14e-277 | 0.675 | 9 | 30 | 6.97e-04 | 6.97e-04 | nan | 1 | 1 | 0 |
| griewank | PSO | 0.0627 | 0.0787 | 30 | 30 | -0.00249 | -0.00249 | nan | 1 | 0 | 0 |
| griewank | RS | 29.2 | 30 | 30 | 30 | 0.0522 | 0.0522 | nan | 1.03 | 0 | 0 |

<!-- ANALYSE MANUELLE : tout ce qui suit ce marqueur est conservé lors d'une régénération -->

## Analyse (rédigée à la main, révisée après relecture)

Chiffres tirés de `synthese.csv`, `echecs_par_graine.csv`, `comparaisons_principales.csv`,
`tests_statistiques.csv`, `biais_origine.csv`, `runs_par_graine.csv`, `shifts.csv`,
`sphere_dec_coordonnee_dominante.csv`, `diagnostic_decalage/` et `diagnostics/`. Les scripts de diagnostic sont
décrits dans `experiments/diagnostics/README.md`.
**SYNTHÉTIQUE** : 5 fonctions de test en dimension 10, un seul budget. Rien ne se généralise au-delà de ce banc,
et rien ne concerne de vrais loups.

### 0. Statut des résultats et seuil d'échec
- **Seuil qui définit un échec, fixé AVANT la campagne** : erreur finale f(best_x) − f* **> 1e-6 pour sphere**,
  **> 1e-2 pour rosenbrock, rastrigin, ackley, griewank**. Ce sont les niveaux de précision fixés de CEC 2005
  (Suganthan et al. 2005 : 1e-6 pour F1-F5, 1e-2 pour F6-F25).
- **Confirmatoire au sens faible** : les 40 comparaisons principales (section « Comparaisons principales »,
  Holm sur 40). Ces comparaisons figuraient au plan initial, mais la famille de 40 a été désignée comme principale
  APRÈS avoir vu les résultats. Ce n'est donc pas un plan pré-enregistré.
- **Exploratoire** : tout le reste, soit les 112 tests (Friedman, comparaisons contre RS, Holm local et global), les
  modes d'échec, λ, les comptages de coordonnées (*post hoc*) et le diagnostic du décalage (`diagnostic_decalage/`).
- Durées mesurées : la campagne complète a pris 851,2 s de temps réel (14 min 19 s avec 8 processus ; journal du
  second calcul, identique au premier qui avait pris 862,3 s). Le diagnostic du décalage à 6 niveaux a pris 108,1 s
  (360 runs). Le présent fichier a été régénéré par `--reanalyse` sans nouveau run, et les CSV de la campagne sont
  identiques à ceux du commit de la phase 1.

### 1. Écart assumé à GWO.m (guides alpha, beta, delta)
Les guides sont les trois meilleures solutions **distinctes** trouvées depuis le début par la meute (mémoire
élitiste), mises à jour après l'évaluation de toute la meute. GWO.m les met à jour loup par loup avec trois tests
successifs et ne décale pas l'ancien alpha vers beta quand un nouvel alpha est trouvé. Raison du choix : suivre le
texte de Mirjalili 2014 (« the first three best solutions obtained so far ») et garder trois guides distincts.
Cet écart **n'explique pas** l'échec sur les fonctions décalées. La transcription littérale de GWO.m écrite par le
relecteur (`tests/reference/gwo_mirjalili.py`) échoue aussi sur sphere décalée, graines 0 à 7
(`diagnostics/gwo_reference_sphere_dec.csv`, produit par `experiments/diagnostics/gwo_invariant.py`) :
- version scalaire : 8 sur 8, dont 4,3e-3, 8,08 et 6,1e-4 pour les graines 0 à 2 ;
- version vectorisée : 8 sur 8. Un test compare désormais notre GWO, pas à pas, à une
transcription indépendante des équations (`tests/test_optim.py::test_gwo_matches_literal_reference`).

### 2. Constat principal : le GWO excelle quand l'optimum est en 0, pas ailleurs
- Non décalé : les quatre variantes GWO atteignent une erreur < 1e-8 sur sphere et ackley, et sur 29 à 30 graines sur
  rastrigin. Le PSO échoue sur rastrigin (30/30) et griewank (30/30).
- Décalé : les variantes GWO échouent sur toutes les graines pour sphere, rosenbrock, rastrigin et griewank, et sur
  26 à 30 graines pour ackley. Le PSO réussit sphere décalée (0/30 échec) et ackley décalée (2/30).
- Comparaisons principales GWO vs PSO (Holm sur 40) : **PSO meilleur** sur rosenbrock non décalé, sphere, rosenbrock,
  ackley et griewank décalés (5 problèmes, r de +0,82 à +1) ; **GWO meilleur** sur rastrigin et griewank non décalés
  (r = −1 et −0,99) ; pas de différence démontrée sur sphere et ackley non décalés (égalités au plancher 1e-8) ni sur
  rastrigin décalé (p = 0,21).
- **Diagnostic exploratoire** (`diagnostic_decalage/`, sphere, 30 graines, toutes les coordonnées à |o_j| = niveau
  × demi-largeur ; Wilcoxon avec Holm sur 6 niveaux) :
  - Erreur finale médiane du GWO : 0 (optimum en 0), puis 1,5e-5, 8,7e-5, 3,7e-4, 9,5e-4 et 1,0e-3 aux niveaux 10,
    25, 50, 75 et 90 %. Le GWO échoue sur 30/30 graines dès 10 %.
  - Jusqu'à 50 %, la racine de l'erreur croît à peu près proportionnellement au décalage : rapports 2,4 et 5,0 pour
    des décalages 2,5 et 5 fois plus grands. Au-delà, la croissance ralentit : rapports 8,0 et 8,2 pour 7,5 et 9 fois.
  - PSO : 0 échec jusqu'à 50 %, puis 11/30 à 75 % et 26/30 à 90 %. **Ces 37 échecs PSO sont tous l'artefact de
    bord** : au moins une coordonnée collée à ±100, et l'erreur vaut exactement n_bord × (100 − |o_j|)². C'est pourquoi
    le GWO « bat » le PSO à 90 % (26 graines sur 30, p Holm = 2,4e-7) ; à 75 %, pas de différence (p = 0,39).
  - Ce sont des observations, pas des tests confirmatoires.
- **Le diagnostic n'explique pas l'ampleur des échecs de la campagne** (`shifts.csv`, section « Amplitude des
  décalages » ci-dessus) :
  - Sur sphere, la norme du décalage de la campagne vaut ‖o‖ / ‖h‖ = 43,5 % en médiane [39,4 ; 46,5], entre 22,8 et
    54,3 %. Elle est donc comparable au niveau 50 % du diagnostic.
  - Pourtant, l'erreur GWO de la campagne sur sphere décalée (médiane 0,19, q75 12,3, max 143) est **bien plus
    grande** que celle du diagnostic à 50 % (médiane 3,7e-4, max 1,2e-3), et même qu'à 90 % (max 2,6e-3).
  - La relation « racine de l'erreur ∝ décalage » ne vaut que pour des décalages de **même amplitude sur toutes les
    coordonnées** ; elle ne se transpose pas à la campagne.
  - **Hypothèse** (*post hoc*, exploratoire, `sphere_dec_coordonnee_dominante.csv`) : dans la campagne, o_j est tiré
    indépendamment par coordonnée, et une coordonnée a souvent un optimum proche de 0 sans y être. Sur sphere, min_j
    |o_j| / h vaut 7 % en médiane, et 0,2 % au minimum. Une telle coordonnée resterait capturée près de 0. Indices :
    - l'erreur GWO est corrélée à min_j |o_j| (Spearman −0,59, p = 6e-4, n = 30 ; MP-3x10 : −0,53, p = 3e-3) ;
    - en médiane, 83 % de l'erreur GWO tient à une seule coordonnée, dont |o_j| ne vaut que 8,5 % de h ;
    - dans les 14 runs GWO dont l'erreur dépasse 1, cette coordonnée finit près de 0 (frac_vers_0 médian 1,03 ;
      |x_j| ≤ 1,7 dans 13 runs sur 14, 4,3 dans le dernier), alors que |o_j| est compris entre 0,2 et 10,8.
    - Le diagnostic, où toutes les coordonnées ont la même amplitude non nulle, ne contient jamais cette
      configuration.
    - Ce n'est qu'une corrélation sur 30 graines. Un diagnostic dédié, faisant varier min_j |o_j| à norme fixée, serait
      nécessaire pour le tester.
- **Hypothèse** (non démontrée) sur le mécanisme : dans D = |C·L − X|, C multiplie les coordonnées absolues du
  guide. Le pas de recherche contient donc un terme proportionnel à |L|, qui ne s'annule que si L ≈ 0. Deux éléments
  appuient cette hypothèse sans la prouver :
  - une variante invariante par translation, avec D = |C·(L − X)| (`experiments/diagnostics/gwo_invariant.py`),
    réussit sphere décalée : erreurs de 1,4e-19 à 2,5e-7 sur les graines 0 à 5, et ≤ 2,5e-7 sur les graines 0 à 7
    (`diagnostics/gwo_reference_sphere_dec.csv`) ;
  - dans le diagnostic, l'erreur résiduelle croît avec |o| ;
  - dans la campagne, l'erreur semble se concentrer sur des coordonnées dont l'optimum est proche de 0 (ci-dessus).
  Le constat de Niu et al. (2019) est reproduit sur ce banc.

### 3. Rosenbrock : échecs graine par graine (seuil 1e-2)
- **Non décalé** : les variantes GWO échouent sur 30/30 graines, erreur médiane 5,6 à 6,2 (min 3,98, max 8,94), en
  « stagnation (diversité conservée) » pour 20 à 26 graines et en « progression lente » sinon.
  - **Ce n'est PAS une preuve du biais vers l'origine.** Les solutions GWO suivent la vallée de Rosenbrock
    x_{j+1} ≈ x_j² (écart max |x_{j+1} − x_j²| ≤ 0,046 sur tous les runs GWO), avec x1 ≈ 0,83. Exemple, graine 0 :
    (0,83 ; 0,69 ; 0,47 ; 0,21 ; 0,008 ; −0,001 ; 0,01 ; …).
  - Dès que x1 < 1, les dernières coordonnées de la vallée s'annulent mécaniquement. Les « 5,5 à 5,8 coordonnées
    piégées en 0 » et le λ ≈ 0,78 rapportés dans `biais_origine.csv` et `echecs_par_graine.csv` en découlent :
    **constat retiré comme argument de biais**. Formulation retenue : le GWO stagne dans la vallée de Rosenbrock.
  - Le PSO échoue sur 18/30 graines (3 5 6 7 10 11 12 13 14 17 18 19 22 23 24 25 26 29). 8 sont au minimum local
    x1 ≈ −1 (erreur 4,0 à 5,6 ; graines 5 6 10 11 19 23 24 26) ; 10 sont entre 0,011 et 0,098, en progression lente.
- **Décalé** : les variantes GWO échouent sur 30/30 graines, avec une queue lourde. GWO : médiane 60,7, q75 3,2e3,
  max 7,3e4, 10 graines au-dessus de 1e3. MP-3x10 : 3 graines au-dessus de 1e3. MP-3x10-sansmig : 5.
  - Des coordonnées z_j ≈ 0 dans le repère de Rosenbrock (|x_j − o_j + 1| < 0,06, donc x_j ≈ o_j − 1 : à nouveau la
    vallée) apparaissent dans 20/30 runs GWO, 22/30 GWO-10, 23/30 MP-3x10-sansmig, 21/30 MP-3x10 et 1/30 PSO.
  - Des coordonnées réellement proches de l'origine (|x_j| < 0,06 alors que |o_j| > 0,6) n'apparaissent que dans
    **8/30 runs GWO** (graines 0 4 5 8 17 21 26 27), 10/30 GWO-10, 4/30 MP-3x10-sansmig, 3/30 MP-3x10 et 0/30 PSO.
    Exemple : graine 5, x3 = −0,007 alors que o3 = 6,33.
  - **La part attribuable à l'origine ne se voit donc que sur une minorité de runs décalés.** Ces comptages sont
    *post hoc* et descriptifs.
  - Mode dominant (règle fixée à l'avance) : « progression lente » (27 à 30 graines), avec une distance normalisée à
    mi-budget ≈ 0,12. **Attention** : pour le GWO, « progression lente » ne veut pas dire « budget insuffisant ».
    a(t) est indexé sur le budget, donc la descente finale est programmée par a → 0 et aurait lieu plus tôt avec un
    budget plus court.
  - Les graines catastrophiques changent d'une variante GWO à l'autre (Spearman GWO vs MP-3x10 = −0,23, p = 0,22,
    n = 30). Ce test non significatif **ne permet pas** de conclure que la difficulté vient de la dynamique plutôt que
    du décalage tiré : l'absence de preuve n'est pas une preuve d'absence.
- **PSO décalé** : 18/30 échecs (graines 0 1 2 3 4 5 8 11 13 16 17 19 20 23 24 26 28 29) :
  - 11 sous 0,03 (progression lente) ;
  - 5 au minimum local (graines 4, 11, 24 et 29 vers 4,0 ; graine 13 à 1,04) ;
  - **2 relevant d'un artefact de bord** : graine 28 (1,32e5), dernière coordonnée collée à −30, sans gain depuis
    10,5 % du budget (t_dernier_gain = 0,105) ; graine 20 (28,5), dernière coordonnée collée à +30
    (t_dernier_gain = 0,081).
  - Avec un bord réfléchissant (`experiments/diagnostics/pso_bord.py`, script du relecteur intégré au dépôt ;
    sortie `diagnostics/pso_bord.csv`), ces deux graines donnent 3,99 et 4,0. Avec un écrêtage qui garde la vitesse,
    l'échec persiste (1,55e5 et 1,32e5).
  - Le PSO de la campagne n'a **pas** été modifié. Cet artefact ne pénalise que le PSO : il rend la comparaison
    prudente pour les conclusions « PSO meilleur », qui restent valides. 4 runs PSO sur rastrigin décalé ont aussi une
    coordonnée au bord (graines 4, 17, 19, 23). Le même artefact explique les 37 échecs PSO du diagnostic aux
    niveaux 75 et 90 % (§2).

### 4. Autres échecs notables
- PSO, convergence prématurée systématique sur rastrigin (29/30 non décalé, 30/30 décalé ; distance ≈ 1e-10 à
  mi-budget) et sur griewank (26/30 dans les deux versions) : l'essaim gbest s'effondre dans un minimum local.
- Griewank non décalé : GWO 10/30 échecs (graines 2 8 10 14 15 16 23 25 26 29), GWO-10 8/30, MP-3x10 9/30,
  MP-3x10-sansmig 3/30. Les erreurs sont juste au-dessus du seuil (médiane des échecs 0,015 à 0,021).
- Rastrigin non décalé : un échec par variante GWO (graine 25 pour GWO, 28 pour GWO-10, 16 pour MP-3x10).

### 5. Tests exploratoires (112) et correction globale
- 112 tests : 22 Friedman et 90 Wilcoxon. Significatifs : 66 bruts, 62 après Holm local, 57 après Holm global.
- **Ce qui survit à Holm global est en grande partie trivial** :
  - 30 Wilcoxon opposent un algorithme à RS ;
  - 11 Friedman du groupe principal contiennent RS, qui est toujours dernier, et en sont largement portés.
- Les tests informatifs qui survivent :
  - 14 Wilcoxon PSO contre GWO ou MP-3x10 ;
  - 1 Wilcoxon d'ablation : MP-3x10 vs MP-3x10-sansmig sur griewank décalé, p Holm global 0,042 ;
  - 1 Friedman d'ablation : rastrigin décalé, p Holm global 0,0497, porté par GWO-10 qui est le pire
    (rang moyen 3,27).
- Perdent leur significativité avec la correction globale : GWO-10 vs GWO sur rastrigin, ackley et griewank décalés,
  le Friedman d'ablation sur griewank décalé et le Friedman d'ablation sur les 10 problèmes.

### 6. Ablation du multi-meutes (budget identique, 100 000 évaluations)
Comparaisons principales, Holm sur 40 :
- **Migration** (MP-3x10 vs MP-3x10-sansmig) : aucun gain démontré. Le seul effet significatif va **contre** la
  migration : sur griewank décalé, la version sans migration est meilleure (r = +0,68, p Holm40 = 0,024 ; elle gagne
  sur 25 graines sur 30).
- **Multi-meutes complet contre GWO** (MP-3x10 vs GWO) : 0 problème significatif sur 10. Les médianes plus basses de
  MP-3x10 sur sphere décalée (3,7e-3 contre 0,19) et rosenbrock décalé (14,2 contre 60,7) ne sont pas confirmées
  (p brutes 0,34 et 0,077).
- **Taille de meute** (GWO-10 vs GWO, budget égal, donc 3 fois plus d'itérations pour GWO-10) : 0 significatif après
  Holm(40). GWO-10 tend à être pire sur rastrigin, ackley et griewank décalés (r = +0,51 à +0,61, p brutes 0,003 à
  0,014).
- **Découpage** (MP-3x10-sansmig vs GWO, exploratoire seulement) : tendance favorable au découpage sur griewank non
  décalé et rosenbrock décalé (p brutes 0,023 et 0,021), qui ne survit à aucune correction.
- Conclusion : avec ces paramètres de la littérature, non réglés, le multi-meutes ne fait pas mieux que le GWO
  standard, et la migration nuit sur un problème. C'est un résultat négatif, rapporté tel quel. Aucune variante ne
  corrige la dégradation sous décalage.

### 7. Biais vers l'origine : ce qui est établi et ce qui ne l'est pas
- **Établi sur ce banc** : la performance du GWO se dégrade fortement dès que l'optimum quitte 0. C'est vrai sur les
  5 fonctions de la campagne et, dans le diagnostic sur sphere, de façon monotone avec l'amplitude du décalage. Le PSO
  n'a pas cette dégradation, sauf quand l'optimum est proche du bord (75 et 90 % dans le diagnostic), à cause de son
  bord absorbant. L'ampleur des échecs GWO de la campagne n'est pas expliquée par la seule amplitude du décalage
  (§2).
- **λ (position finale)** : il faut le comparer à la recherche aléatoire, ligne de base non biaisée par la dynamique.
  Pour RS, λ médian vaut 0,125 sur rastrigin décalé et 0,059 sur rosenbrock décalé (`biais_origine.csv`) : le
  domaine étant centré sur 0, un point quelconque est en moyenne « plus près » de l'origine que l'optimum décalé.
  - Les variantes GWO donnent 0,135 à 0,215 sur rastrigin décalé, à peine au-dessus de RS, et 0,003 à 0,014 sur
    rosenbrock décalé, en dessous de RS.
  - **λ ne constitue donc pas une preuve d'attraction vers l'origine** ; l'argument est retiré.
  - Sur rosenbrock non décalé, λ ≈ 0,78 reflète la vallée (§3), pas l'origine.
- **Coordonnées réellement proches de 0** : visibles sur une minorité de runs décalés de Rosenbrock (8/30 pour le GWO).
  C'est compatible avec un biais coordonnée par coordonnée, mais *post hoc* et minoritaire.
- **Mécanisme** : hypothèse du terme C·L (§2), appuyée mais non prouvée.

### 8. Limites
- Une seule dimension (D = 10) et un seul budget (1e5). Cinq fonctions classiques, sans rotation.
- PSO en gbest avec bord absorbant par écrêtage : artefact démontré sur 2 graines de rosenbrock décalé (§3) et sur
  les 37 échecs du diagnostic à 75 et 90 % (§2). La topologie en anneau est implémentée mais pas évaluée.
- Le diagnostic du décalage met toutes les coordonnées à la même amplitude. Il ne reproduit pas la structure des
  décalages de la campagne et n'en explique pas l'ampleur. L'hypothèse de la coordonnée proche de 0 (§2) repose sur
  une corrélation post hoc sur 30 graines et n'a pas été testée par un protocole dédié.
- Les scripts du relecteur (`experiments/diagnostics/`, `tests/reference/`) sont des diagnostics : la variante
  invariante par translation n'est pas un algorithme du projet et n'a pas été évaluée sur la campagne.
- Paramètres du multi-meutes (3 × 10, 10 %, toutes les 10 itérations) non réglés et non explorés : l'absence d'effet
  de la migration ne vaut que pour ce réglage.
- La famille des 40 comparaisons principales a été désignée après avoir vu les résultats. Les seuils d'échec CEC sont
  externes mais arbitraires : la plupart des échecs GWO sur griewank non décalé sont juste au-dessus.
- La frontière entre « convergence prématurée » et « stagnation » dépend du seuil de 1e-3 sur la distance normalisée,
  à comparer aux ≈ 3e-3 du GWO sur Rosenbrock. Pour le GWO, « progression lente » ne mesure pas un manque de budget.
- λ, les coordonnées piégées ou au bord, et le diagnostic du décalage sont *post hoc* ou exploratoires.
- La taille d'effet r (rang-bisériale, Kerby 2014) range les seules différences non nulles, alors que le Wilcoxon de
  Pratt classe aussi les zéros. En présence d'égalités, les deux ne reposent donc pas exactement sur les mêmes rangs.
- Le Friedman global, avec les problèmes comme blocs, n'a que 10 blocs, qui ne sont pas des tirages indépendants
  d'une population de problèmes.
