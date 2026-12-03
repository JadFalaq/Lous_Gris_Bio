# Module RL – bandit contextuel de chasse (SYNTHÉTIQUE) – NOTES (mode --quick)

Le plan déclaré par l'agent rl-edp (antériorité non vérifiable par un tiers, aucun commit) est dans `results/rl/NOTES.md`.

<!-- DEBUT RESULTATS AUTO (généré par experiments/run_rl.py) -->

## Résultats (SYNTHÉTIQUE) – mode quick

**Mode --quick : vérification que le script tourne, aucune conclusion à en tirer** (5 graines, T = 500).

- Graines 0 à 4 (5), horizon T = 500, réglage sur les graines 1000 à 1004.
- Durées mesurées : diagnostic 0,1 s, réglage 1,6 s, campagne 0,3 s, total 3,4 s.

### Hypothèses de la simulation (SYNTHÉTIQUE)
1. Bandit contextuel, pas un processus de décision markovien : les contextes sont tirés i.i.d. et l'action choisie n'influence ni l'état, ni l'énergie, ni le stress suivants. Une vraie chasse est séquentielle (la traque mène à l'attaque, l'attaque coûte de l'énergie) ; ce n'est pas modélisé.
2. Loi des contextes : état ∈ (repos, recherche, traque, attaque) avec probabilités (0,30 ; 0,30 ; 0,25 ; 0,15), énergie ~ U(0,1), stress ~ U(0,1), indépendants entre eux (hypothèse irréaliste : un loup en attaque n'a pas la même distribution d'énergie qu'un loup au repos).
3. Récompense r = 1,0·gain − 0,5·coût − 1,0·risque + bruit, bruit ~ N(0 ; 0,3²) homoscédastique, indépendant entre tours et actions. Tables de gain, coût et risque choisies à la main (commentées dans `loupgris/env.py`), non estimées sur des données.
4. Gain = table état × action + pente en énergie ; « se_reposer » rapporte 0,45·(1 − énergie) (récupération).
5. Coût = dépense d'énergie de base + fatigue (1 − énergie), linéaire.
6. Risque = base + pente en stress (linéaire) + part non linéaire.
7. Part non linéaire (intensité nu ∈ [0,1], nu = 1 dans l'environnement de référence) : (NL1) le gain de « attaquer » est multiplié par (1 − nu) + nu·sigmoïde((énergie − 0,40)/0,05) ; (NL2) risque += nu·κ_a·stress²·(1 − énergie), κ = (0 ; 0,10 ; 0,35 ; 0,70 ; 0) pour (chercher, approcher, encercler, attaquer, se_reposer). À nu = 0, l'espérance est exactement linéaire dans les variables des agents (vérifié par test).
8. Les agents linéaires voient [one-hot(état), énergie, stress] (6 variables) ; ni interaction ni terme carré. La part non linéaire n'est pas représentable avec ces variables : par construction elle ne favorise pas LinUCB (LinUCB et epsilon-greedy partagent le même modèle ridge). Mesuré : elle pénalise davantage LinUCB, dont l'avantage sur epsilon-greedy diminue (voir « Effet de la part non linéaire »).
9. Oracle : connaît l'espérance vraie μ(x, a), jamais le bruit. Regret = pseudo-regret Σ_t [max_a μ(x_t, a) − μ(x_t, a_t)] (moins variable que le regret réalisé, qui est aussi rapporté dans `runs_par_graine.csv`).
10. Les données sont SYNTHÉTIQUES ; elles ne disent rien de vrais loups. La hiérarchie alpha/beta/delta est une abstraction (Mech 1999) et n'intervient pas ici.


### Diagnostic de l'environnement seul (`diagnostic_environnement.csv`)

| nu | regret/tour aléatoire | regret/tour meilleure approx. linéaire | action optimale changée vs nu = 0 |
|---|---|---|---|
| 1.0 | 0,3246 | 0,0074 | 9,0 % |
| 0.5 | 0,2971 | 0,0005 | 6,7 % |
| 0.0 | 0,2777 | 0,0000 | 0,0 % |

La « meilleure approximation linéaire » est la politique gloutonne des moindres carrés de μ sous la loi des contextes : c'est l'ordre de grandeur du regret par tour qu'un agent linéaire garde même avec des données infinies (biais de spécification ; un agent en ligne n'atteint pas forcément exactement cette politique, ses données n'étant pas tirées selon la même loi).

### Réglage (graines de réglage, nu = 1, `reglage.csv`)

| agent | paramètre | médiane | Q1 | Q3 |
|---|---|---|---|---|
| LinUCB | 0.05 | 56,9 | 54,1 | 57,8 |
| LinUCB | 0.1 | 45,8 | 39,3 | 46,4 |
| LinUCB | 0.2 | 37,1 | 29,5 | 42,7 |
| LinUCB | 0.5 | 33,5 | 33,3 | 33,9 |
| LinUCB | 1.0 | 38,4 | 36,3 | 41,3 |
| LinUCB | 2.0 | 53,5 | 51,0 | 53,8 |
| epsilon-greedy | 0.01 | 53,8 | 53,0 | 56,8 |
| epsilon-greedy | 0.02 | 50,8 | 44,6 | 57,8 |
| epsilon-greedy | 0.05 | 44,9 | 39,7 | 49,9 |
| epsilon-greedy | 0.1 | 51,6 | 44,9 | 53,0 |
| epsilon-greedy | 0.2 | 64,2 | 61,8 | 65,9 |
| epsilon-greedy | 0.3 | 68,3 | 65,3 | 71,6 |

Retenus (médiane minimale) : **alpha = 0.5** pour LinUCB, **eps = 0.05** pour epsilon-greedy. Gelés pour toutes les expériences sur les graines 0 à 29 (nu = 1, 0,5 et 0).

### Regret final par agent (`synthese.csv`)

| nu | agent | médiane | Q1 | Q3 | ratio médian vs aléatoire | part du gain de l'oracle capturée |
|---|---|---|---|---|---|---|
| 1.0 (référence) | LinUCB | 41,7 | 29,5 | 41,8 | 0,254 | 74,6 % |
| 1.0 (référence) | epsilon-greedy | 46,6 | 45,2 | 52,7 | 0,293 | 70,7 % |
| 1.0 (référence) | aléatoire | 155,5 | 154,1 | 156,5 | 1,000 | 0,0 % |
| 1.0 (référence) | oracle | 0,0 | 0,0 | 0,0 | 0,000 | 100,0 % |
| 0.5 | LinUCB | 29,3 | 26,7 | 36,7 | 0,206 | 79,4 % |
| 0.5 | epsilon-greedy | 46,5 | 44,9 | 46,5 | 0,314 | 68,6 % |
| 0.5 | aléatoire | 142,7 | 142,4 | 143,3 | 1,000 | 0,0 % |
| 0.5 | oracle | 0,0 | 0,0 | 0,0 | 0,000 | 100,0 % |
| 0.0 | LinUCB | 31,6 | 27,8 | 36,9 | 0,238 | 76,2 % |
| 0.0 | epsilon-greedy | 51,0 | 49,4 | 53,1 | 0,376 | 62,4 % |
| 0.0 | aléatoire | 135,4 | 132,5 | 135,5 | 1,000 | 0,0 % |
| 0.0 | oracle | 0,0 | 0,0 | 0,0 | 0,000 | 100,0 % |

Ratio = regret de l'agent / regret de l'aléatoire, graine par graine (médiane). Part du gain de l'oracle = 1 − ratio : fraction de l'écart de récompense espérée entre l'aléatoire et l'oracle que l'agent récupère. L'oracle a un regret nul par définition.

### Famille de 3 comparaisons (EXPLORATOIRE, non préenregistrée ; nu = 1, Holm sur ces 3 tests ; `tests_statistiques.csv`)

| comparaison (a vs b) | p brute | p Holm | rang-bisériale (a − b) | médiane des différences | graines où a < b | conclusion |
|---|---|---|---|---|---|---|
| LinUCB vs aléatoire | 0,0625 | 0,1875 | -1,000 | -122,6 | 5/5 | pas de différence significative après Holm |
| LinUCB vs epsilon-greedy | 0,1875 | 0,1875 | -0,733 | -15,7 | 4/5 | pas de différence significative après Holm |
| epsilon-greedy vs aléatoire | 0,0625 | 0,1875 | -1,000 | -109,0 | 5/5 | pas de différence significative après Holm |

Convention : rang-bisériale < 0 ⇒ a a le plus petit regret (meilleur).

LinUCB n'est pas significativement différent d'epsilon-greedy sur l'environnement de référence nu = 1 (résultat exploratoire).

### Exploratoire : mêmes comparaisons à nu = 0,5 et nu = 0

| nu | comparaison | p brute | p Holm (famille locale) | p Holm global (9 tests) | rang-bisériale |
|---|---|---|---|---|---|
| 0.5 | LinUCB vs aléatoire | 0,0625 | 0,1875 | 0,5625 | -1,000 |
| 0.5 | LinUCB vs epsilon-greedy | 0,1250 | 0,1875 | 0,5625 | -0,867 |
| 0.5 | epsilon-greedy vs aléatoire | 0,0625 | 0,1875 | 0,5625 | -1,000 |
| 0.0 | LinUCB vs aléatoire | 0,0625 | 0,1875 | 0,5625 | -1,000 |
| 0.0 | LinUCB vs epsilon-greedy | 0,0625 | 0,1875 | 0,5625 | -1,000 |
| 0.0 | epsilon-greedy vs aléatoire | 0,0625 | 0,1875 | 0,5625 | -1,000 |

Ces tests sont exploratoires, comme la famille à nu = 1 ; la colonne Holm global corrige sur les 9 tests de la campagne.

### Effet de la part non linéaire (exploratoire)

- LinUCB : regret final médian 31,6 (nu = 0) → 29,3 (nu = 0,5) → 41,7 (nu = 1).
- epsilon-greedy : regret final médian 51,0 (nu = 0) → 46,5 (nu = 0,5) → 46,6 (nu = 1).
- nu = 1.0 : regret par tour sur la 2e moitié (médiane) LinUCB 0,0427, epsilon-greedy 0,0666 ; perte par tour de la meilleure approximation linéaire 0,0074 (repère, pas un plancher).
- nu = 0.5 : regret par tour sur la 2e moitié (médiane) LinUCB 0,0292, epsilon-greedy 0,0631 ; perte par tour de la meilleure approximation linéaire 0,0005 (repère, pas un plancher).
- nu = 0.0 : regret par tour sur la 2e moitié (médiane) LinUCB 0,0419, epsilon-greedy 0,0772 ; perte par tour de la meilleure approximation linéaire 0,0000 (repère, pas un plancher).
- Perte de la meilleure approximation linéaire × T (repère, pas un plancher : un agent en ligne peut faire mieux ou moins bien, ses données ne suivant pas la loi des contextes) : 0,0 (nu = 0), 0,2 (nu = 0,5), 3,7 (nu = 1). À nu = 1, LinUCB perd 0,0427 par tour en fin de parcours, contre 0,0074 pour ce repère.
- **La part non linéaire réduit l'avantage de LinUCB** : de nu = 0 à nu = 1, le regret médian de LinUCB augmente de 32,0 %, celui d'epsilon-greedy de -8,6 %. Rapport LinUCB / epsilon-greedy : rapport des médianes 0,620 → 0,631 → 0,895 ; médiane des rapports par graine 0,704 → 0,618 → 0,710 (nu = 0 → 0,5 → 1).
- Aléatoire : 135,4 (nu = 0), 155,5 (nu = 1) ; les environnements diffèrent, donc les regrets bruts entre nu ne sont pas directement comparables : voir aussi le ratio vs aléatoire ci-dessus.

### Queue de distribution de LinUCB (résultat négatif partiel, exploratoire)

- nu = 1.0 : LinUCB dépasse 150 sur 0/5 graines, maximum 45,1 ; epsilon-greedy fait mieux que LinUCB sur 1 graine(s) (1).
- nu = 0.5 : LinUCB dépasse 150 sur 0/5 graines, maximum 40,8 ; epsilon-greedy fait mieux que LinUCB sur 1 graine(s) (1).
- nu = 0.0 : LinUCB dépasse 150 sur 0/5 graines, maximum 53,5 ; epsilon-greedy fait mieux que LinUCB sur 0 graine(s).

Le seuil 150 est descriptif : il a été choisi APRÈS examen des données, lors de la relecture, et ne figurait pas au plan. À nu = 1, LinUCB a une médiane de 41,7 mais Q3 = 41,8 et un maximum de 45,1 : la médiane cache une queue lourde, et sur une partie de ces graines epsilon-greedy fait mieux que LinUCB. C'est un résultat négatif partiel : l'avantage médian de LinUCB ne vaut pas pour toutes les graines quand la part non linéaire est présente.

Figures : `regret_cumule.png` (médiane et Q1–Q3, 3 valeurs de nu), `regret_effet_non_lineaire.png` (LinUCB et epsilon-greedy, nu = 1 vs nu = 0, échelles log), `regret_final_boites.png`.

<!-- FIN RESULTATS AUTO -->
