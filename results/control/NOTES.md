# Module contrôle – NOTES

## Plan fixé avant exécution (ne pas modifier)

Rédigé par le team lead le 2026-12-01, avant toute écriture de code ou exécution de la phase 2. Ce plan est committé avant le lancement de l'agent controle ; l'historique git en fait foi. Toute déviation doit être signalée dans une section séparée, sans réécrire celle-ci.

### Famille de comparaisons principales (confirmatoire)
Trois variantes, toutes sur `multipack_optimize` (3 meutes de 10, migration toutes les 10 itérations, même configuration que MP-3x10 en phase 1) :

| Variante | a(t) | Taux de migration |
|---|---|---|
| GWO linéaire | 2 → 0 linéaire (défaut) | 0,1 fixe (défaut) |
| Flou | contrôleur flou seul | contrôleur flou seul |
| HMM + flou | contrôleur HMM (a priori) + flou | contrôleur HMM + flou |

Comparaisons, chacune sur les 10 problèmes de la phase 1 (sphere, rosenbrock, rastrigin, ackley, griewank ; décalés et non décalés) :
1. GWO linéaire vs Flou
2. GWO linéaire vs HMM + flou
3. Flou vs HMM + flou

Soit **30 tests**, corrigés par **Holm sur ces 30 tests seulement**, seuil 0,05.

### Protocole
- D = 10, budget = 100 000 évaluations par run, identique pour les trois variantes.
- 30 graines (0 à 29) ; décalages identiques à la phase 1 à graine égale (`benchmarks.py`).
- Mesure : erreur finale avec plancher 1e-8 (erreur < 1e-8 comptée 0).
- Test : Wilcoxon apparié par graine, méthode de Pratt ; taille d'effet : rang-bisériale appariée, signe explicite (quelle variante est meilleure) ; nombre de graines gagnées par chaque variante.
- Seuil d'échec (descriptif) : identique à la phase 1, erreur > 1e-6 sur sphere, > 1e-2 ailleurs (CEC 2005).
- Aucun réglage des règles floues ni des paramètres du HMM du contrôleur sur les graines 0 à 29 de ces 10 problèmes. Tout réglage préalable éventuel se fait sur d'autres graines (≥ 1000), est documenté, et est terminé avant la campagne.

### Statut du reste
Tout le reste est **exploratoire** : Friedman, autres comparaisons, activation des règles, trajectoires de a et du taux, variantes supplémentaires, analyses par graine. Les données de ces expériences sont **SYNTHÉTIQUES** (fonctions de test) et ne disent rien de vrais loups. Le HMM du contrôleur a des paramètres fixés a priori : c'est une analogie, pas un modèle appris sur des loups.

---

*Les sections qui suivent ont été ajoutées par l'agent controle APRÈS le plan ci-dessus, qui n'a pas été modifié.*

## Ce qui a été construit

- `loupgris/hmm.py` : HMM gaussien diagonal générique (numpy). Forward-backward à mise à l'échelle (Rabiner 1989), avec émissions calculées en log puis décalées par leur maximum. Viterbi en log. Filtrage causal `filter_probs` (alpha normalisé, aucune observation après t) et filtre en ligne `HMMFilter`. Baum-Welch sur des séquences indépendantes, regroupées par classe de longueur et complétées par des NaN : jamais enchaînées. Les observations NaN sont marginalisées. Plusieurs initialisations, l'initialisation i utilisant `default_rng((seed, i))`. Plancher de variance, BIC.
- `loupgris/fuzzy.py` : flou de Mamdani, 3 entrées (energy, stress, distance) à 3 termes chacune (partition de Ruspini), 27 règles commentées (R01 à R27). Opérateurs : ET = min, implication min, agrégation max, centroïde. Sorties : a dans [0, 2] (5 termes) et taux dans [0, 1] (4 termes, sommets 0 ; 0,1 ; 0,3 ; 0,6, d'où un taux maximal de 0,6 par conception).
  - **Centroïde aux extrêmes** : les termes extrêmes sont des triangles symétriques centrés sur la borne, dans un univers étendu ([-0,5 ; 2,5] pour a). Un terme seul donne donc exactement 0 ou 2, alors que l'épaule classique (0, 0, 0,5) plafonne à 0,167. Le test `test_extremes_are_reached` le vérifie, et `test_outputs_in_bounds_and_clip_is_only_a_safety_net` montre que l'écrêtage final ne sert jamais.
  - Les règles suivent des principes posés a priori : P1, a ne croît pas quand l'énergie baisse ; P2, le taux ne décroît pas avec le stress ; P3, stagnation + contraction ⇒ relance de a ; P4 (intention), stagnation avec loups dispersés ⇒ pas de relance.
  - **Ce que vérifient exactement les règles** (correction après relecture) :
    - P1 et P2 sont respectés **au niveau des règles** (table des conséquents, testé). Sur la sortie continue, il reste de petites violations dues au centroïde : sur une grille de 41³ points, a diminue d'au plus 0,009 quand l'énergie augmente, et le taux baisse d'au plus 0,005 quand le stress augmente.
    - **P4 n'est pas respecté à énergie moyenne** : R18 (énergie moyenne, stress haut, distance haute) donne a « moyen », alors que R12 (même situation, stress bas) donne a « faible ». Le stress y relève donc a. P4 tient à énergie haute (R09 « fort » < R03 « max ») et à énergie basse (R27 = R21 = « faible »).
    - C'est une incohérence de la base écrite a priori. Elle n'est pas corrigée, car ce serait un réglage post hoc. R18 est active dans 0 % des itérations de la campagne.
- `loupgris/controller.py` :
  - `FuzzyController` (flou seul) ;
  - `HMMFuzzyController` : un HMM à 4 états STATES (repos, recherche, traque, attaque), aux **paramètres fixés a priori à la main** (moyennes d'émission sur (stress, distance), écart-type 0,25, diagonale de transition 0,90, cycle recherche → traque → attaque → repos). Il filtre causalement (stress, distance), et le flou reçoit leur espérance sous la croyance filtrée. Les 27 règles sont les mêmes : la seule différence entre les deux variantes est ce filtre.
  - **Ce HMM est une analogie algorithmique : il n'est ni appris sur des loups ni validé par des données réelles.**
- Aucun réglage des règles ni des paramètres du HMM du contrôleur, sur aucune graine. Ils ont été écrits une seule fois, avant toute exécution sur des fonctions de test. Seules exécutions préalables à la campagne : un essai de bon fonctionnement sur rastrigin décalée (graine 1000) et `--quick` (graines 1000 à 1002, budget 3 000). Ni l'un ni l'autre n'a entraîné de modification.
- **Transparence** : le 2026-12-02 à 19:35:42 UTC, avant d'écrire les règles, l'agent a lu dans `results/optim/runs_par_graine.csv` les médianes des erreurs de MP-3x10 (graines 0 à 29) de la phase 1 et les durées moyennes des runs. L'objectif était d'estimer le temps de calcul et de connaître l'état de la phase 1. Ce n'est pas un réglage : aucune règle n'a été comparée ni ajustée à ces chiffres. Mais les graines du plan avaient déjà été vues pour cette configuration, en phase 1.

## Déviations

Aucune déviation par rapport au plan fixé : 3 variantes, D = 10, budget 100 000, graines 0 à 29, 10 problèmes, plancher 1e-8, Wilcoxon de Pratt, Holm sur les 30 tests, rang-bisériale signée, graines gagnées. Le plan ne précisait pas deux choix, faits a priori et sans réglage :
1. comment le HMM se combine au flou (le flou reçoit les entrées filtrées) ;
2. le taux maximal de 0,6.

Contrôle de cohérence : les 300 runs « GWO linéaire » sont identiques bit à bit aux runs MP-3x10 de la phase 1 (`coherence_phase1.csv` : 300 / 300).

## Résultats de l'ablation (SYNTHÉTIQUE : fonctions de test, rien sur de vrais loups)

Commande : `.venv/bin/python experiments/run_control.py --part ablation --workers 7`. 900 runs en 1 041 s de temps mural actif (somme des durées de run : 7 230 s). La machine s'est mise en veille pendant la campagne : l'écart horaire début-fin est de 53 163 s, sans signification.

### Famille principale (confirmatoire) — `comparaisons_principales.csv`

Convention : d = erreur(A) − erreur(B), erreurs avec plancher 1e-8. r < 0 signifie que A a les plus petites erreurs. Les p de Holm en gras sont < 0,05. Les « graines gagnées » comptent les graines où l'erreur de A est strictement inférieure à celle de B, et inversement.

| Comparaison (A vs B) | Problème | p brute | p Holm (30) | r signé | Sens | Graines A / B / égalités | Médianes A ; B |
|---|---|---|---|---|---|---|---|
| GWO linéaire vs Flou | sphere_nondec | 1 | 1 | +0.000 | aucun | 0 / 0 / 30 | 0 ; 0 |
| GWO linéaire vs Flou | rosenbrock_nondec | 0.00619 | 0.136 | -0.561 | A meilleure | 24 / 6 / 0 | 5.61 ; 6.22 |
| GWO linéaire vs Flou | rastrigin_nondec | 0.18 | 1 | -0.600 | A meilleure | 4 / 1 / 25 | 0 ; 0 |
| GWO linéaire vs Flou | ackley_nondec | 1 | 1 | +0.000 | aucun | 0 / 0 / 30 | 0 ; 0 |
| GWO linéaire vs Flou | griewank_nondec | 0.945 | 1 | +0.121 | B meilleure | 7 / 6 / 17 | 0 ; 0 |
| GWO linéaire vs Flou | sphere_dec | 0.031 | 0.589 | -0.449 | A meilleure | 25 / 5 / 0 | 0.00368 ; 21.1 |
| GWO linéaire vs Flou | rosenbrock_dec | 1.37e-04 | **0.00343** | -0.751 | A meilleure | 26 / 4 / 0 | 14.2 ; 436 |
| GWO linéaire vs Flou | rastrigin_dec | 4.97e-05 | **0.00129** | -0.789 | A meilleure | 25 / 5 / 0 | 7.32 ; 13.8 |
| GWO linéaire vs Flou | ackley_dec | 1.30e-07 | **3.52e-06** | -0.948 | A meilleure | 27 / 3 / 0 | 0.897 ; 3.59 |
| GWO linéaire vs Flou | griewank_dec | 3.73e-09 | **1.12e-07** | -0.996 | A meilleure | 29 / 1 / 0 | 0.675 ; 1.28 |
| GWO linéaire vs HMM + flou | sphere_nondec | 1 | 1 | +0.000 | aucun | 0 / 0 / 30 | 0 ; 0 |
| GWO linéaire vs HMM + flou | rosenbrock_nondec | 0.00871 | 0.183 | -0.540 | A meilleure | 22 / 8 / 0 | 5.61 ; 6.22 |
| GWO linéaire vs HMM + flou | rastrigin_nondec | 0.309 | 1 | -0.600 | A meilleure | 3 / 1 / 26 | 0 ; 0 |
| GWO linéaire vs HMM + flou | ackley_nondec | 1 | 1 | +0.000 | aucun | 0 / 0 / 30 | 0 ; 0 |
| GWO linéaire vs HMM + flou | griewank_nondec | 0.332 | 1 | -0.251 | A meilleure | 11 / 7 / 12 | 0 ; 0 |
| GWO linéaire vs HMM + flou | sphere_dec | 0.0175 | 0.349 | -0.492 | A meilleure | 25 / 5 / 0 | 0.00368 ; 24.5 |
| GWO linéaire vs HMM + flou | rosenbrock_dec | 2.83e-04 | **0.0068** | -0.720 | A meilleure | 26 / 4 / 0 | 14.2 ; 478 |
| GWO linéaire vs HMM + flou | rastrigin_dec | 0.00186 | **0.0429** | -0.630 | A meilleure | 22 / 8 / 0 | 7.32 ; 12.6 |
| GWO linéaire vs HMM + flou | ackley_dec | 9.31e-09 | **2.70e-07** | -0.987 | A meilleure | 28 / 2 / 0 | 0.897 ; 3.65 |
| GWO linéaire vs HMM + flou | griewank_dec | 9.31e-09 | **2.70e-07** | -0.987 | A meilleure | 29 / 1 / 0 | 0.675 ; 1.23 |
| Flou vs HMM + flou | sphere_nondec | 1 | 1 | +0.000 | aucun | 0 / 0 / 30 | 0 ; 0 |
| Flou vs HMM + flou | rosenbrock_nondec | 0.715 | 1 | +0.080 | B meilleure | 14 / 16 / 0 | 6.22 ; 6.22 |
| Flou vs HMM + flou | rastrigin_nondec | 0.191 | 1 | +0.467 | B meilleure | 1 / 4 / 25 | 0 ; 0 |
| Flou vs HMM + flou | ackley_nondec | 1 | 1 | +0.000 | aucun | 0 / 0 / 30 | 0 ; 0 |
| Flou vs HMM + flou | griewank_nondec | 0.228 | 1 | -0.477 | A meilleure | 10 / 7 / 13 | 0 ; 0 |
| Flou vs HMM + flou | sphere_dec | 0.73 | 1 | -0.075 | A meilleure | 16 / 14 / 0 | 21.1 ; 24.5 |
| Flou vs HMM + flou | rosenbrock_dec | 0.73 | 1 | -0.075 | A meilleure | 16 / 14 / 0 | 436 ; 478 |
| Flou vs HMM + flou | rastrigin_dec | 0.503 | 1 | +0.144 | B meilleure | 16 / 14 / 0 | 13.8 ; 12.6 |
| Flou vs HMM + flou | ackley_dec | 0.245 | 1 | -0.247 | A meilleure | 20 / 10 / 0 | 3.59 ; 3.65 |
| Flou vs HMM + flou | griewank_dec | 0.477 | 1 | +0.153 | B meilleure | 12 / 18 / 0 | 1.28 ; 1.23 |

**Conclusion (résultat négatif, rapporté tel quel).** 8 tests sur 30 sont significatifs après Holm, **tous en faveur du GWO linéaire** :
- GWO linéaire > Flou sur rosenbrock, rastrigin, ackley et griewank décalées ;
- GWO linéaire > HMM + flou sur les quatre mêmes problèmes.

Sur sphere décalée, l'effet va dans le même sens (25 graines sur 30 pour le linéaire) mais n'est pas significatif après correction. Sur les fonctions non décalées, les trois variantes atteignent le plancher sur la plupart des graines (égalités), **sauf rosenbrock_nondec**, où aucune ne l'atteint : médianes 5,61, 6,22 et 6,22, avec 30 échecs sur 30 pour chacune. Le HMM n'apporte rien de mesurable au flou : 0 test significatif sur 10, effets faibles et de signes mélangés. Avec les règles et le HMM fixés a priori, **sur ces 10 problèmes (D = 10, budget 1e5), le contrôle flou dégrade le GWO multi-meutes au lieu de l'améliorer**.

**Seuil d'échec du plan** (CEC 2005 : erreur > 1e-6 sur sphere, > 1e-2 ailleurs ; `synthese.csv`, colonne `n_echecs`, recoupée avec `runs_par_graine.csv`). Nombre d'échecs sur 30 graines :

| Problème | GWO linéaire | Flou | HMM + flou |
|---|---|---|---|
| sphere_nondec | 0 | 0 | 0 |
| rosenbrock_nondec | 30 | 30 | 30 |
| rastrigin_nondec | 1 | 4 | 3 |
| ackley_nondec | 0 | 0 | 0 |
| griewank_nondec | 9 | 9 | 12 |
| sphere_dec | 30 | 30 | 30 |
| rosenbrock_dec | 30 | 30 | 30 |
| rastrigin_dec | 30 | 30 | 30 |
| ackley_dec | **29** | 30 | 30 |
| griewank_dec | 30 | 30 | 30 |

**Les 8 différences significatives portent toutes sur des problèmes décalés où les trois variantes échouent au seuil CEC** : 30 échecs sur 30, sauf le linéaire sur ackley_dec (29). « Le linéaire est meilleur » veut donc dire « échoue moins loin de l'optimum » : aucune des trois variantes ne résout ces problèmes avec ce budget.

### Pourquoi (exploratoire) — `activation_regles.csv`, `trajectoires.csv`, figures

- **Le stress sature.** Sur les 900 runs, aux 51 points de trajectoire, stress = 1 dans 89 % des cas pour le GWO linéaire et 95 % pour les deux contrôleurs. La médiane vaut 1 dès 4 % du budget (`trajectoires.csv`), pour les trois variantes. Avec 30 loups et la mémoire élitiste des guides, 10 itérations consécutives sans gain > 1e-8·max(1, |meilleur|) sont la norme, pas l'exception. De plus, une fois le meilleur score sous 1e-8 (fonctions non décalées), aucun gain n'est plus possible.
- **La distance s'effondre vite.** Elle est d'environ 0,2 dès 2 % du budget et d'environ 0,1 à mi-budget. Elle n'est > 0,5 que dans 2 % des points.
- **Les règles du coin (stress haut, distance basse) dominent.** Pour le flou seul, R16 (énergie moyenne) est active dans 97 % des itérations, R07 (énergie haute) dans 47 %, R25 (énergie basse) dans 50 %. Elles produisent toutes la « relance » P3 : a = max, fort ou moyen, et un taux fort ou moyen. En médiane, a ≈ 1,5 à mi-budget et ≈ 0,93 à la fin (contre 1,0 et 0 pour la loi linéaire). Le taux de migration vaut environ 0,5 au lieu de 0,1. **Le contrôleur n'entre jamais en phase d'exploitation fine.** C'est compatible avec ses moins bons résultats sur les fonctions décalées, qui demandent une convergence fine en fin de budget. Ce mécanisme n'a pas été testé par une expérience dédiée.
- **Règles jamais ou presque jamais actives.** R09, R18, R21, R24 et R27 (distance haute avec stress ≥ moyen, ou énergie basse) : 0 % des itérations dans 99 à 100 % des runs. R06 et R15 : 0 à 0,1 %. R03 et R12 : 0,1 %. La moitié environ de la base de règles est inutile dans ce régime de fonctionnement.
- **HMM + flou.** La croyance filtrée reste sur « repos » (stress haut, distance basse) dans 93 à 98 % des itérations selon le problème (`occupation_etats_hmm_controleur.csv`). « Recherche » ne dure que les premières itérations. Les entrées lissées sont alors quasi constantes, (0,9 ; 0,1) : le filtre retire le peu de variation que le flou recevait, sans changer le régime de fonctionnement. C'est compatible avec l'absence de différence avec le flou seul (mécanisme non testé). Rappel : les noms d'états sont une analogie et ne disent rien du comportement de loups.
- **Friedman** (exploratoire, `friedman_exploratoire.csv`) : différence globale sur les 5 problèmes décalés et sur rosenbrock non décalée (p Holm(10) ≤ 0,0073), avec le linéaire au meilleur rang moyen partout.

Ces constats indiquent ce qu'une variante devrait changer : un seuil de gain relatif plus grand pour le stress, une fenêtre plus longue, ou des règles de fin de budget qui imposent a → 0 quel que soit le stress. Mais **toute modification serait un réglage post hoc**. Elle devrait se faire sur des graines ≥ 1000 et être évaluée comme une nouvelle expérience exploratoire. Elle n'a pas été faite ici.

Fichiers : `runs_par_graine.csv`, `comparaisons_principales.csv`, `synthese.csv`, `friedman_exploratoire.csv`, `echecs_par_graine.csv`, `activation_regles.csv`, `activation_regles_par_probleme.csv`, `occupation_etats_hmm_controleur.csv`, `trajectoires.csv`, `coherence_phase1.csv`, `runs_ablation.pkl.gz` (données brutes pour `--reanalyse`), `convergence_decale.png`, `convergence_non_decale.png`, `trajectoires_a_taux.png`, `activation_regles.png`, `etats_hmm_controleur.png`. Le mode `--quick` (graines 1000 à 1002, budget 3 000) écrit dans `quick/` et ne sert qu'à vérifier le script.

## HMM des « régimes de mouvement » sur données RÉELLES (Latham Alberta)

Données : Latham A. D. M., Latham M. C., Boyce M. S., Boutin S., « Latham Alberta Wolves », Movebank Data Repository, doi:10.5441/001/1.7vr1k987, CC0.

Les pas viennent EXCLUSIVEMENT de l'API de l'agent supervise : `load_latham` puis `make_steps(df, dt_h=2, tol_min=15, max_dop=None | 6)`. Aucun chargeur propre, aucune lecture directe de `data/`.
- **Version de l'API** (non committée) : `loupgris/data.py`, SHA-256 `6ea37edeec7da92ff086a1477441225cdcb1ea2c003a84572ee18f02c17005ba`, modifié le 2026-12-02 à 19:39:48 UTC.
- Cette même version a servi à toutes les exécutions, vérifiée au début et à la fin de l'exécution complète. Les exécutions sont : la première exécution `--quick` de la partie HMM (2026-12-02 vers 19:51 UTC, sorties écrasées depuis), l'exécution complète (2026-12-03 de 10:37 à 10:51 UTC) et la relance `--quick` complète avec le script final (2026-12-03 de 10:52 à 10:54 UTC), **dont viennent les fichiers actuels de `quick/`**.
- `pytest tests/test_supervised.py` : 28 passed avant et après l'exécution complète.
- Détail : `hmm_reel_version_api.txt` et `hmm_reel_version_api.csv`.

Ce HMM n'a **rien à voir avec le HMM du contrôleur** : ses régimes sont appris par Baum-Welch et décrits par leurs statistiques, **sans aucune étiquette de comportement** (ni repos, ni recherche, ni traque, ni attaque).

### Choix (fixés avant l'exécution de la partie B, docstring de `experiments/run_control.py`)

- **Séquences** = segments de `make_steps`, c'est-à-dire des pas consécutifs de 2 h ± 15 min sans coupure. Deux segments ne sont jamais enchaînés. Tous relevés : 8 106 pas, 2 155 segments, 12 loups ; DOP ≤ 6 : 5 208 pas, 2 064 segments.
- **Observations** :
  - y1 = ln(max(longueur du pas, 1 m)). La longueur s'étale sur plus de 3 ordres de grandeur, avec un mode du bruit GPS vers 5 à 20 m et des déplacements de plusieurs km : le log rend les deux modes comparables à des gaussiennes.
  - y2 = cos(angle de virage), qui mesure la persistance de direction (+1 tout droit, −1 demi-tour).
  - sin(angle) a été écarté : il est symétrique gauche/droite, de moyenne voisine de 0 quel que soit le régime, donc peu informatif.
  - **Pas très courts** (< 50 m, seuil de `data.py`) : leur angle est dominé par le bruit GPS, et `make_steps` met alors `turn_rad` à NaN (aussi au premier pas d'un segment). Le HMM **marginalise** la coordonnée manquante : le pas compte par sa longueur seule, et la séquence n'est pas coupée. 67 % des pas n'ont pas d'angle défini.
- **Normalisation** (moyenne, écart-type) apprise sur l'entraînement seul de chaque pli. Les log-vraisemblances sont rapportées dans les unités d'origine (correction du jacobien).
- **Hors échantillon** :
  - leave-one-wolf-out sur 12 plis (critère principal) ;
  - découpage temporel purgé sur 2 plis à fenêtre croissante : coupures aux quantiles 0,6 et 0,8 des dates de début de pas ; entraînement sur les pas finissant au moins 72 h avant la coupure ; test sur les pas commençant au moins 72 h après, jusqu'à la coupure suivante.
- **BIC** sur toutes les données, avec n = nombre de pas.
- K = 1 sert de référence sans dynamique ; K = 2, 3, 4 sont les modèles comparés.
- 10 initialisations par ajustement, initialisation i : `default_rng((2026, i))`. Initialisation de type k-means++, au plus 500 itérations, tolérance relative 1e-7, plancher de variance 1e-3 en unités standardisées.

### Résultats — `hmm_reel_selection.csv`, `hmm_reel_lowo_par_loup.csv`, `hmm_reel_temporel.csv`, `hmm_reel_lowo_victoires.csv`

Commande : `.venv/bin/python experiments/run_control.py --part hmm --workers 7`. 120 ajustements en 364 s ; 792 s au total, préparation et Viterbi compris.

| Relevés | K | p | log-vrais. hors éch. / pas, LOWO ↑ | log-vrais. hors éch. / pas, temporel ↑ | BIC ↓ | Inits à < 0,1 du meilleur (sur 10) |
|---|---|---|---|---|---|---|
| tous | 1 | 4 | −2,664 | −2,647 | 43 179 | 10 |
| tous | 2 | 11 | −2,451 | −2,456 | 39 730 | 7 |
| tous | 3 | 20 | −2,356 | −2,346 | 38 088 | 1 |
| tous | 4 | 31 | **−2,283** | **−2,286** | **37 058** | 2 |
| DOP ≤ 6 | 1 | 4 | −2,602 | −2,578 | 27 110 | 10 |
| DOP ≤ 6 | 2 | 11 | −2,410 | −2,418 | 25 039 | 6 |
| DOP ≤ 6 | 3 | 20 | −2,301 | −2,303 | 23 998 | 1 |
| DOP ≤ 6 | 4 | 31 | **−2,240** | **−2,238** | **23 426** | 6 |

- **Les trois critères choisissent K = 4**, sur les deux jeux de relevés.
  - LOWO : K = 4 bat K = 3 pour 12 loups sur 12 (tous relevés) et 11 sur 12 (DOP ≤ 6 ; exception, le loup 23).
  - Temporel : K = 4 est meilleur sur chacun des 2 plis.
  - Tout HMM (K ≥ 2) bat nettement la référence sans dynamique (K = 1).
- **Prudence** : la vraisemblance croît encore de 3 à 4 sans plateau. Dans la plage demandée, on ne peut donc pas parler d'un « vrai » nombre de régimes. Une part du gain vient probablement du défaut d'ajustement gaussien de cos(virage), qui a des pics près de +1 et de −1 sur un support borné (voir `hmm_reel_regimes.png`) : des états étroits captent ces pics.
- Les log-vraisemblances par pas ne se comparent pas entre « tous » et « DOP ≤ 6 », qui sont des données différentes.
- **Optima locaux** : pour K = 3, une seule initialisation sur 10 atteint la meilleure vraisemblance. 10 initialisations sont un minimum.

### Description des régimes (ajustement sur toutes les données ; `hmm_reel_regimes.csv`)

Les régimes sont numérotés par longueur de pas moyenne croissante. Pas géométrique = exp(moyenne de ln pas). Séjour moyen = 2 h / (1 − A_kk). « Angle défini » = part des pas du régime (Viterbi) dont l'angle est défini.

**K = 4, tous relevés :**

| Régime | Pas géométrique | Médiane des pas (Viterbi) | Moy. cos(virage) (sd) | Occupation stationnaire | Séjour moyen | Part de pas < 50 m | Angle défini |
|---|---|---|---|---|---|---|---|
| 1/4 | 20 m | 18 m | +0,08 (0,59) | 0,49 | 6,3 h | 77 % | 9 % |
| 2/4 | 463 m | 375 m | −0,94 (0,06) | 0,13 | 2,6 h | 0 % | 52 % |
| 3/4 | 1 332 m | 1 771 m | +0,94 (0,06) | 0,17 | 2,9 h | 0 % | 100 % |
| 4/4 | 1 829 m | 1 984 m | +0,24 (0,52) | 0,21 | 3,1 h | 0 % | 40 % |

Lecture descriptive :
- un régime de pas très courts, au niveau du bruit GPS, le plus persistant (séjour d'environ 6 h) ; son paramètre d'angle repose sur 9 % de ses pas seulement, donc il est peu fiable ;
- un régime de pas d'environ 400 m avec des demi-tours quasi systématiques (cos ≈ −0,94) ;
- un régime de longs pas en ligne droite (cos ≈ +0,94) ;
- un régime de longs pas à virages dispersés.

La part de pas de nuit (20 h à 6 h, heure d'Edmonton) varie peu d'un régime à l'autre (41 à 46 %). Elle n'est pas modélisée. **Ces descriptions ne disent pas ce que fait le loup** (chasse, déplacement, repos) : aucune donnée de comportement ne les valide.

**K = 2 et K = 3** :
- K = 2 sépare les pas courts (géom. 72 m, occupation 0,78, séjour 13 h) des pas longs et droits (2,1 km, cos +0,86).
- K = 3, tous relevés : pas courts (17 m ; le cos −0,96 du régime ne repose que sur 5 % d'angles définis), pas longs à virages dispersés (750 m, cos −0,06), pas longs et droits (1,4 km, cos +0,93).

### Sensibilité au DOP (DOP ≤ 6)

- Même choix de K = 4 par les trois critères, même structure : un régime court (14 m, occupation 0,45, séjour 5,7 h), un régime à demi-tours (398 m, cos −0,93), un régime long et droit (2,2 km, cos +0,95) et un régime long à virages dispersés (804 m, cos +0,32).
- Ce qui change : l'ordre des deux régimes longs par longueur moyenne, et le cos moyen du régime court (+0,91 contre +0,08). Ce dernier ne repose que sur 3 % et 9 % d'angles définis : il n'est **pas** interprétable.
- Pour K = 3, la composition change davantage. Tous relevés : court / long dispersé / long droit. DOP ≤ 6 : court / long droit (1,0 km, 11 % des pas) / long dispersé (1,2 km). Le régime long droit est beaucoup plus rare avec DOP ≤ 6. Les régimes à K = 3 sont donc moins stables que ceux à K = 4.

### Limites (HMM réel)

- **Séquences très courtes** : médiane de 2 pas par segment, maximum de 72. Le calendrier des relevés rend rares les suites de pas de 2 h ± 15 min. Les transitions s'estiment donc surtout sur peu de paires, et les durées de séjour (2,6 à 13 h) restent proches de la résolution de 2 h.
- **Émissions gaussiennes diagonales** : cos(virage) est borné et bimodal (pics en ±1), donc mal décrit par une gaussienne. Exemple, à K = 4 sur tous les relevés : le régime 3 a 100 % de ses angles définis, avec un cos moyen de +0,94 et un écart-type de 0,06. C'est une gaussienne étroite posée contre la borne +1, qui capte le pic des pas droits plutôt qu'un régime de déplacement distinct. Une loi de von Mises sur l'angle, ou une loi gamma sur la longueur, seraient plus adaptées mais sortent du « HMM gaussien » demandé. Une corrélation longueur/angle au sein d'un régime n'est pas modélisée non plus.
- **Angles manquants (67 %)** : ils sont marginalisés, ce qui suppose un manque au hasard sachant le régime. Or le manque dépend de la longueur (pas courts) : le paramètre d'angle des régimes courts est donc mal identifié.
- **12 loups seulement**, sur 2006-2007 : le leave-one-wolf-out a 12 plis, et l'hétérogénéité entre loups n'est pas modélisée (pas d'effets aléatoires).
- **Pas de validation comportementale** : sans observation de terrain, les régimes restent des descriptions statistiques.

Fichiers : `hmm_reel_selection.csv`, `hmm_reel_lowo_par_loup.csv`, `hmm_reel_lowo_victoires.csv`, `hmm_reel_temporel.csv`, `hmm_reel_regimes.csv`, `hmm_reel_version_api.csv`, `hmm_reel_version_api.txt`, `hmm_reel_selection.png`, `hmm_reel_regimes.png`.

## Tests — `tests/test_control.py` (80 tests depuis la relecture ; 73 auparavant)

- **Énumération brute de tous les K^T chemins**, avec des densités recalculées par scipy : log-vraisemblance forward, filtre sur chaque préfixe, lissage, marginales de paires (xi), Viterbi (chemin et log-probabilité), avec et sans observations manquantes.
- **Cas construits à la main** :
  - un Viterbi dont le retour arrière est indispensable ;
  - forme close d'une longue séquence (T = 5 000) à états i.i.d., qui sanctionne l'oubli de normalisation et le sous-dépassement ;
  - un seul état ;
  - nombre de paramètres et BIC.
- **Baum-Welch** :
  - une itération EM comparée aux comptages attendus par énumération brute ;
  - log-vraisemblance non décroissante ;
  - récupération d'un HMM SYNTHÉTIQUE connu (moyennes à 0,1 près, A à 0,04 près) ;
  - séquences jamais enchaînées ;
  - reproductibilité par graine ;
  - version vectorisée identique à la version par séquence.
- **Filtrage causal** :
  - modifier le futur ne change pas le filtre passé, alors que le lissage, lui, change ;
  - le filtre en ligne est identique au filtre par lot ;
  - le contrôleur HMM + flou est causal et utilise bien la croyance filtrée.
- **Flou** :
  - les 27 combinaisons sont couvertes une seule fois ;
  - chaque règle, au sommet de ses termes, donne son conséquent (table de spécification réécrite dans le test) ;
  - les extrêmes 0 et 2 sont atteints ;
  - centroïdes calculés à la main (1,25 ; 0,0884615 ; 0,138889) ;
  - sorties dans les bornes, l'écrêtage ne servant que de filet ;
  - principes P1 et P2.
- **Contrôleurs** : contrat avec `multipack_optimize` (n_evals == budget, history non croissante, a et taux dans les bornes, un `step` par itération, `reset` reproductible).
- **Mutations vérifiées par l'agent** (première série : faite **en place** dans les fichiers de la racine, avec sauvegarde puis restauration ; l'état final a été vérifié propre par le relecteur ; les mutations suivantes ont été faites dans des copies du scratchpad) : 20 mutations détectées sur 21.
  - Détectées : normalisation forward oubliée (version par séquence et version vectorisée), transition transposée (forward, backward, xi, Viterbi, filtre en ligne, forward et backward vectorisés), Viterbi sans retour arrière correct, filtre remplacé par le lissage (lecture du futur), transitions vers le remplissage comptées, pas M faux (pi, variance non centrée), règles inversées (R19, R15), extrême sans univers étendu, implication produit au lieu de min, entrées stress et distance échangées, HMM ignoré.
  - Non détectée : retirer le masque de `gamma` dans le pas M. C'est un **mutant équivalent** : les positions de remplissage sont des NaN, donc `obs` = 0 et leurs contributions aux sommes du pas M sont déjà nulles ; pi n'utilise que t = 0, toujours une vraie position. Aucun résultat ne peut changer.


## Corrections après relecture indépendante (aucun chiffre de résultat modifié)

- **Nouveaux tests** (80 au total), sur données SYNTHÉTIQUES construites :
  - pipeline du HMM réel : `sequences` (une séquence par segment, jamais d'enchaînement), `temporal_split` (entraînement fini ≥ 72 h avant la coupure, test commencé ≥ 72 h après, écart ≥ 144 h, aucun segment commun, test après la coupure), normalisation (modifier le test ne change ni mu, ni sd, ni ll_train) et jacobien (log-vraisemblance d'origine = log-vraisemblance normalisée − Σ log sd, calculée à la main avec scipy) ;
  - Baum-Welch : une itération via `baum_welch(init=m, max_iter=1)` est identique à `_em_step` sur des séquences séparées de longueurs différentes.
- **Restructuration** de `experiments/run_control.py` pour rendre ces étapes testables : `fit_standardization`, `standardize` et `raw_loglik` sont sortis de `fit_task`. `temporal_split` exclut désormais explicitement du test tout segment présent dans l'entraînement ; c'est sans effet sur Latham, où aucun segment n'est commun et où l'écart entraînement-test est de 144 à 150 h selon le pli.
- **Mutations dans des copies** (scratchpad) : M19 (Baum-Welch enchaîne les séquences), M33 (`sequences` enchaîne les segments), M34 (normalisation apprise sur entraînement + test), M35 (PURGE_H = 0), M36 (test placé avant la coupure) et M37 (jacobien oublié) font chacune échouer au moins un test ; la copie non modifiée passe les 80 tests.
- **Identité des résultats vérifiée** :
  - `--reanalyse` redonne les 31 CSV de `results/control/` identiques octet pour octet (SHA-256) ;
  - la partie HMM réel, relancée dans une copie du projet, redonne les 5 CSV `hmm_reel_*` identiques octet pour octet.
- **Textes corrigés** : seuil d'échec et comptes d'échecs (section ablation), formulation causale remplacée par « compatible avec », portée de la conclusion restreinte à ces 10 problèmes, exception rosenbrock_nondec, saturation du stress dès 4 % du budget, P4 et violations continues de P1 et P2 (ici et dans la docstring de `fuzzy.py`), mutations initiales faites en place, horodatage de l'exécution `--quick`, lecture préalable des médianes de la phase 1, argument du régime 3 à K = 4 pour la limite gaussienne.
