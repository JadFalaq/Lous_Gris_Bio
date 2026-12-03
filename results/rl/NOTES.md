# Module RL – bandit contextuel de chasse (SYNTHÉTIQUE) – NOTES

## Statut du plan (à lire en premier)

- **Antériorité non vérifiable.** Selon l'agent rl-edp (déclaration non vérifiable par un tiers), le plan ci-dessous a été rédigé le 2026-12-02 vers 19 h 39 UTC (date du fichier : 19:39:31), avant toute exécution d'un agent de bandit, et le fichier avait alors l'empreinte sha256 `d306baa6f769c56900f29bebe9db76665a37e0d0985f377c3faff74c1051bf71`. Rien ne permet à un tiers de le vérifier : aucun commit ne contient ce plan, ni `loupgris/env.py`, `loupgris/bandit.py` ou `results/rl/` ; le fichier d'origine n'existe plus ; ni l'empreinte actuelle du fichier ni celle de la section du plan ne valent `d306baa6…`, à cause des retouches décrites ci-dessous. Le commit isolé du plan a été refusé par le système de permissions de la session ; la consigne de commit a ensuite été annulée.
- **Exécutions du bandit avant tout commit** (heures selon l'agent et selon les dates des fichiers) : agents lancés par `pytest` peu après 19 h 40 ; une première série `--quick` puis complète entre 19 h 40 et 19 h 46 (heures non conservées, fichiers écrasés) ; une seconde série, dont viennent les CSV actuels : `--quick` de 19:46:52 à 19:46:56, mode complet de 19:46:58 à 19:47:58.
- **Réécritures de ce fichier et des CSV de tests** :
  1. 2026-12-02 à 19:47:58 : `run_rl.py` (mode complet) réécrit le bloc RÉSULTATS AUTO, placé après le plan. Selon l'agent, la section du plan avait encore l'empreinte d'origine après cette réécriture.
  2. 2026-12-02, de 19:56:53 à 19:57:01 (dates des fichiers) : retouche faite par l'agent sur consigne de l'utilisateur, avec un script Python ponctuel de remplacements de chaînes exactes, lancé en ligne de commande et non conservé dans le projet. Ce qui a changé :
     - ajout de la première version de cette section ;
     - dans le plan et dans le bloc RÉSULTATS AUTO de `results/rl/NOTES.md` et `results/rl/quick/NOTES.md` : retrait des mentions « fixé avant exécution », « committé » et « confirmatoire », et nouveaux titres pour la famille ;
     - dans `results/rl/tests_statistiques.csv` et `results/rl/quick/tests_statistiques.csv` (19:56:54), colonne `family` : le libellé **`principale`** a été remplacé par `trois_comparaisons_nu=1.0_exploratoire` sur 3 lignes dans chaque fichier, avec un contrôle automatique que toutes les colonnes numériques sont restées identiques ;
     - un renvoi à l'erratum a été ajouté à côté du chiffre de 72 %.
     
     Le libellé d'origine de la famille est donc connu : `principale`, valeur de `fam` dans `run_rl.py` au moment des exécutions.
  3. 2026-12-03, après relecture indépendante : réécriture à la main de cette section, du titre et de l'introduction du plan, et de la section des écarts ; régénération du bloc RÉSULTATS AUTO et des figures par `run_rl.py --reanalyse`, qui relit les CSV existants sans lancer aucun agent et sans écrire aucun CSV. Les sha256 de tous les CSV de `results/rl/` ont été vérifiés identiques avant et après.
- **Famille de 3 comparaisons** : selon l'agent (non vérifiable), elle est inchangée depuis la version de 19 h 39 : LinUCB vs aléatoire, LinUCB vs epsilon-greedy, epsilon-greedy vs aléatoire, sur le regret final à nu = 1, Wilcoxon de Pratt, Holm sur ces 3 tests ; protocole, grilles de réglage et graines également.
- **Conséquence** : les comparaisons du bandit **ne sont pas préenregistrées**. Elles sont présentées comme **EXPLORATOIRES**, y compris la famille de 3 comparaisons et sa correction de Holm.

## Plan déclaré par l'agent (antériorité non vérifiable)

Selon l'agent rl-edp (non vérifiable par un tiers), rédigé le 2026-12-02 vers 19 h 39 UTC, avant toute exécution d'un agent de bandit (ni `--quick` ni mode complet). Aucun commit ne le contient. Les déviations sont signalées dans une section séparée, en fin de fichier.

Selon l'agent, ce qui a été exécuté avant ce plan : uniquement une vérification de l'environnement SEUL (aucun agent), sur 200 000 contextes tirés avec une graine hors campagne (12345), pour vérifier qu'il n'est pas dégénéré. Constats : action optimale à nu = 1 répartie en chercher 34 %, approcher 10 %, encercler 8 %, attaquer 8 %, se_reposer 40 % ; l'action optimale change entre nu = 0 et nu = 1 dans 72 % des contextes [chiffre FAUX, valeur correcte 9,3 % : voir l'erratum en fin de fichier] ; la politique gloutonne de la meilleure approximation linéaire (moindres carrés sur l'espérance) a un regret de 0,0076 par tour à nu = 1 (0 à nu = 0, 0,0005 à nu = 0,5), contre environ 0,32 pour l'aléatoire [valeurs du contrôle rapide, faites sur d'autres tirages de contextes ; `diagnostic_environnement.csv` donne 0,007505 à nu = 1 et 0,000564 à nu = 0,5 : voir l'erratum]. La part non linéaire est donc réelle mais une approximation linéaire en rend compte en grande partie. Selon l'agent (non vérifiable : `loupgris/env.py` n'est dans aucun commit), les poids de l'environnement n'ont pas été modifiés après cette vérification.

### Environnement (SYNTHÉTIQUE)
Défini dans `loupgris/env.py` (poids et tables commentés). Contexte i.i.d. = (état ∈ STATES, énergie ~ U(0,1), stress ~ U(0,1)) ; récompense = 1,0·gain − 0,5·coût − 1,0·risque + N(0, 0,3²). Intensité non linéaire nu ∈ [0,1] ; environnement de référence : **nu = 1**.

### Agents
- LinUCB disjoint (Li et al. 2010), régularisation ridge λ = 1 (A = I au départ), variables [one-hot(état), énergie, stress].
- Epsilon-greedy linéaire : même modèle ridge, action gloutonne avec probabilité 1 − ε, uniforme sinon.
- Aléatoire uniforme.
- Oracle : argmax de l'espérance vraie (référence du regret, regret nul par définition).
- Hyperparamètres choisis sur les graines **1000 à 1029** (jamais 0 à 29), nu = 1, même horizon : α ∈ {0,05 ; 0,1 ; 0,2 ; 0,5 ; 1 ; 2} et ε ∈ {0,01 ; 0,02 ; 0,05 ; 0,1 ; 0,2 ; 0,3} (6 valeurs chacun, même effort de réglage), critère = médiane du regret final ; égalité → plus petite valeur. Ces valeurs sont ensuite gelées pour toutes les autres expériences.

### Protocole
- 30 graines (0 à 29), horizon **T = 5 000** tours, identique pour tous les agents.
- Appariement : à graine égale, mêmes contextes et même bruit pour tous les agents (`np.random.default_rng` uniquement) ; l'aléa d'exploration de chaque agent a son propre générateur dérivé de la graine.
- Mesure : regret cumulé (pseudo-regret) R_T = Σ_t [max_a μ(x_t, a) − μ(x_t, a_t)], μ = espérance vraie.

### Famille de 3 comparaisons (EXPLORATOIRE, non préenregistrée : voir « Statut du plan »)
Sur le regret final R_T, nu = 1, graines 0 à 29 :
1. LinUCB vs aléatoire
2. LinUCB vs epsilon-greedy
3. epsilon-greedy vs aléatoire

Wilcoxon signé apparié bilatéral, méthode de Pratt ; taille d'effet rang-bisériale appariée (`loupgris/stats.py`) ; **Holm sur ces 3 tests seulement**, seuil 0,05.

### Statut du reste
Tout le reste est **exploratoire** : nu = 0 et nu = 0,5 (effet de la part non linéaire, mêmes hyperparamètres), courbes de regret, récompense réalisée, regret de la meilleure approximation linéaire, autres tests éventuels (rapportés avec Holm global sur tous les tests de la campagne). Le mode `--quick` (moins de graines, horizon court, dossier `results/rl/quick/`) sert seulement à vérifier que le script tourne ; on n'en tire aucune conclusion.

Les données sont **SYNTHÉTIQUES** ; elles ne disent rien de vrais loups. La hiérarchie alpha/beta/delta est une abstraction (Mech 1999).

<!-- DEBUT RESULTATS AUTO (généré par experiments/run_rl.py) -->

## Résultats (SYNTHÉTIQUE) – mode complet

- Graines 0 à 29 (30), horizon T = 5000, réglage sur les graines 1000 à 1029.
- Durées mesurées : diagnostic 0,8 s, réglage 25,4 s, campagne 30,1 s, total 61,3 s.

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
| 1.0 | 0,3240 | 0,0075 | 9,3 % |
| 0.5 | 0,2965 | 0,0006 | 7,1 % |
| 0.0 | 0,2775 | 0,0000 | 0,0 % |

La « meilleure approximation linéaire » est la politique gloutonne des moindres carrés de μ sous la loi des contextes : c'est l'ordre de grandeur du regret par tour qu'un agent linéaire garde même avec des données infinies (biais de spécification ; un agent en ligne n'atteint pas forcément exactement cette politique, ses données n'étant pas tirées selon la même loi).

### Réglage (graines de réglage, nu = 1, `reglage.csv`)

| agent | paramètre | médiane | Q1 | Q3 |
|---|---|---|---|---|
| LinUCB | 0.05 | 284,5 | 184,8 | 396,4 |
| LinUCB | 0.1 | 231,6 | 154,8 | 275,1 |
| LinUCB | 0.2 | 182,6 | 156,8 | 229,6 |
| LinUCB | 0.5 | 143,8 | 75,8 | 160,5 |
| LinUCB | 1.0 | 89,1 | 84,3 | 94,0 |
| LinUCB | 2.0 | 139,2 | 135,7 | 145,9 |
| epsilon-greedy | 0.01 | 202,8 | 181,4 | 309,5 |
| epsilon-greedy | 0.02 | 211,3 | 165,0 | 245,0 |
| epsilon-greedy | 0.05 | 197,2 | 159,4 | 238,0 |
| epsilon-greedy | 0.1 | 242,7 | 219,0 | 257,0 |
| epsilon-greedy | 0.2 | 373,4 | 367,0 | 385,3 |
| epsilon-greedy | 0.3 | 533,8 | 519,0 | 548,3 |

Retenus (médiane minimale) : **alpha = 1.0** pour LinUCB, **eps = 0.05** pour epsilon-greedy. Gelés pour toutes les expériences sur les graines 0 à 29 (nu = 1, 0,5 et 0).

### Regret final par agent (`synthese.csv`)

| nu | agent | médiane | Q1 | Q3 | ratio médian vs aléatoire | part du gain de l'oracle capturée |
|---|---|---|---|---|---|---|
| 1.0 (référence) | LinUCB | 86,2 | 80,4 | 109,6 | 0,053 | 94,7 % |
| 1.0 (référence) | epsilon-greedy | 176,1 | 156,0 | 225,5 | 0,108 | 89,2 % |
| 1.0 (référence) | aléatoire | 1616,3 | 1605,8 | 1632,1 | 1,000 | 0,0 % |
| 1.0 (référence) | oracle | 0,0 | 0,0 | 0,0 | 0,000 | 100,0 % |
| 0.5 | LinUCB | 76,0 | 73,7 | 80,8 | 0,052 | 94,8 % |
| 0.5 | epsilon-greedy | 159,0 | 144,3 | 186,9 | 0,106 | 89,4 % |
| 0.5 | aléatoire | 1480,0 | 1469,9 | 1493,2 | 1,000 | 0,0 % |
| 0.5 | oracle | 0,0 | 0,0 | 0,0 | 0,000 | 100,0 % |
| 0.0 | LinUCB | 61,9 | 57,0 | 66,9 | 0,045 | 95,5 % |
| 0.0 | epsilon-greedy | 138,4 | 120,5 | 167,3 | 0,100 | 90,0 % |
| 0.0 | aléatoire | 1386,3 | 1376,2 | 1394,2 | 1,000 | 0,0 % |
| 0.0 | oracle | 0,0 | 0,0 | 0,0 | 0,000 | 100,0 % |

Ratio = regret de l'agent / regret de l'aléatoire, graine par graine (médiane). Part du gain de l'oracle = 1 − ratio : fraction de l'écart de récompense espérée entre l'aléatoire et l'oracle que l'agent récupère. L'oracle a un regret nul par définition.

### Famille de 3 comparaisons (EXPLORATOIRE, non préenregistrée ; nu = 1, Holm sur ces 3 tests ; `tests_statistiques.csv`)

| comparaison (a vs b) | p brute | p Holm | rang-bisériale (a − b) | médiane des différences | graines où a < b | conclusion |
|---|---|---|---|---|---|---|
| LinUCB vs aléatoire | 1,86e-09 | 5,59e-09 | -1,000 | -1532,6 | 30/30 | LinUCB a un regret plus faible (significatif après Holm) |
| LinUCB vs epsilon-greedy | 6,15e-08 | 6,15e-08 | -0,961 | -75,6 | 27/30 | LinUCB a un regret plus faible (significatif après Holm) |
| epsilon-greedy vs aléatoire | 1,86e-09 | 5,59e-09 | -1,000 | -1427,8 | 30/30 | epsilon-greedy a un regret plus faible (significatif après Holm) |

Convention : rang-bisériale < 0 ⇒ a a le plus petit regret (meilleur).

LinUCB a un regret final médian plus faible qu'epsilon-greedy sur l'environnement de référence nu = 1 (résultat exploratoire ; voir plus bas la queue de distribution de LinUCB).

### Exploratoire : mêmes comparaisons à nu = 0,5 et nu = 0

| nu | comparaison | p brute | p Holm (famille locale) | p Holm global (9 tests) | rang-bisériale |
|---|---|---|---|---|---|
| 0.5 | LinUCB vs aléatoire | 1,86e-09 | 5,59e-09 | 1,68e-08 | -1,000 |
| 0.5 | LinUCB vs epsilon-greedy | 1,86e-09 | 5,59e-09 | 1,68e-08 | -1,000 |
| 0.5 | epsilon-greedy vs aléatoire | 1,86e-09 | 5,59e-09 | 1,68e-08 | -1,000 |
| 0.0 | LinUCB vs aléatoire | 1,86e-09 | 5,59e-09 | 1,68e-08 | -1,000 |
| 0.0 | LinUCB vs epsilon-greedy | 1,86e-09 | 5,59e-09 | 1,68e-08 | -1,000 |
| 0.0 | epsilon-greedy vs aléatoire | 1,86e-09 | 5,59e-09 | 1,68e-08 | -1,000 |

Ces tests sont exploratoires, comme la famille à nu = 1 ; la colonne Holm global corrige sur les 9 tests de la campagne.

### Effet de la part non linéaire (exploratoire)

- LinUCB : regret final médian 61,9 (nu = 0) → 76,0 (nu = 0,5) → 86,2 (nu = 1).
- epsilon-greedy : regret final médian 138,4 (nu = 0) → 159,0 (nu = 0,5) → 176,1 (nu = 1).
- nu = 1.0 : regret par tour sur la 2e moitié (médiane) LinUCB 0,0070, epsilon-greedy 0,0217 ; perte par tour de la meilleure approximation linéaire 0,0075 (repère, pas un plancher).
- nu = 0.5 : regret par tour sur la 2e moitié (médiane) LinUCB 0,0065, epsilon-greedy 0,0188 ; perte par tour de la meilleure approximation linéaire 0,0006 (repère, pas un plancher).
- nu = 0.0 : regret par tour sur la 2e moitié (médiane) LinUCB 0,0038, epsilon-greedy 0,0166 ; perte par tour de la meilleure approximation linéaire 0,0000 (repère, pas un plancher).
- Perte de la meilleure approximation linéaire × T (repère, pas un plancher : un agent en ligne peut faire mieux ou moins bien, ses données ne suivant pas la loi des contextes) : 0,0 (nu = 0), 2,8 (nu = 0,5), 37,5 (nu = 1). À nu = 1, LinUCB perd 0,0070 par tour en fin de parcours, contre 0,0075 pour ce repère : il fait MIEUX que le repère, qui n'est donc pas un plancher.
- **La part non linéaire réduit l'avantage de LinUCB** : de nu = 0 à nu = 1, le regret médian de LinUCB augmente de 39,3 %, celui d'epsilon-greedy de 27,3 %. Rapport LinUCB / epsilon-greedy : rapport des médianes 0,447 → 0,478 → 0,490 ; médiane des rapports par graine 0,436 → 0,491 → 0,527 (nu = 0 → 0,5 → 1).
- Aléatoire : 1386,3 (nu = 0), 1616,3 (nu = 1) ; les environnements diffèrent, donc les regrets bruts entre nu ne sont pas directement comparables : voir aussi le ratio vs aléatoire ci-dessus.

### Queue de distribution de LinUCB (résultat négatif partiel, exploratoire)

- nu = 1.0 : LinUCB dépasse 150 sur 6/30 graines (1 : 183,8, 4 : 181,2, 5 : 165,1, 8 : 158,2, 12 : 166,3, 16 : 165,7), maximum 183,8 ; epsilon-greedy fait mieux que LinUCB sur 3 graine(s) (4, 5, 16).
- nu = 0.5 : LinUCB dépasse 150 sur 0/30 graines, maximum 147,4 ; epsilon-greedy fait mieux que LinUCB sur 0 graine(s).
- nu = 0.0 : LinUCB dépasse 150 sur 0/30 graines, maximum 94,4 ; epsilon-greedy fait mieux que LinUCB sur 0 graine(s).

Le seuil 150 est descriptif : il a été choisi APRÈS examen des données, lors de la relecture, et ne figurait pas au plan. À nu = 1, LinUCB a une médiane de 86,2 mais Q3 = 109,6 et un maximum de 183,8 : la médiane cache une queue lourde, et sur une partie de ces graines epsilon-greedy fait mieux que LinUCB. C'est un résultat négatif partiel : l'avantage médian de LinUCB ne vaut pas pour toutes les graines quand la part non linéaire est présente.

Figures : `regret_cumule.png` (médiane et Q1–Q3, 3 valeurs de nu), `regret_effet_non_lineaire.png` (LinUCB et epsilon-greedy, nu = 1 vs nu = 0, échelles log), `regret_final_boites.png`.

<!-- FIN RESULTATS AUTO -->

## Écarts au plan et erratum (rédigé après exécution, section manuelle)

1. **Erratum du plan (chiffre faux, poids inchangés selon l'agent).** Le plan indique que « l'action optimale change entre nu = 0 et nu = 1 dans 72 % des contextes ». Ce chiffre est FAUX : le contrôle rapide fait avant le plan comparait deux tirages de contextes différents. Sur les mêmes contextes (`diagnostic_environnement.csv`, 200 000 contextes, graine 12345), la valeur correcte est **9,3 %** (7,1 % à nu = 0,5). Les autres chiffres du plan concordent avec le CSV à l'arrondi près, sans être identiques mot pour mot, car le contrôle rapide utilisait d'autres tirages de contextes : regret par tour de la meilleure approximation linéaire 0,0076 (plan) contre 0,007505 (CSV) à nu = 1, et 0,0005 (plan) contre 0,000564 (CSV) à nu = 0,5 ; la répartition des actions optimales (34 / 10 / 8 / 8 / 40 %) et le regret par tour de l'aléatoire (≈ 0,32 ; CSV 0,3240) concordent. La part non linéaire est donc plus modeste que ce que suggérait le plan.
2. **Plan non committé, donc non préenregistré.** Selon l'agent, le plan a été rédigé le 2026-12-02 vers 19 h 39 UTC, avant toute exécution d'un agent de bandit, avec l'empreinte `d306baa6…` ; ce n'est pas vérifiable par un tiers (voir « Statut du plan »). Le commit isolé de ce fichier a été refusé par le système de permissions de la session ; il n'a pas été retenté après les premières exécutions, puisqu'il aurait daté le plan d'après celles-ci. La formulation du plan a été retouchée ensuite sur consigne de l'utilisateur.
3. **Exécutions d'agents avant la campagne.**
   - (a) `pytest tests/test_rl_pde.py` : tests unitaires et un test d'apprentissage (nu = 0, T = 2 000, graines 100 à 102, alpha = 0,5 et eps = 0,1 fixés dans le test).
   - Trois tests utilisaient d'abord les graines **7, 11 et 12, qui font partie des graines de la campagne (0 à 29)**. Elles ont donc servi avant la campagne, à nu = 1 :
     - graine 7 : les quatre agents sur 300 tours, alpha = 0,5 et eps = 0,1 ;
     - graine 11 : l'oracle seul sur 400 tours ;
     - graine 12 : l'oracle seul sur 20 000 tours.
     
     Aucun réglage n'a été fait sur ces exécutions et leurs résultats n'ont pas été examinés au-delà du succès des tests, mais cet usage a bien eu lieu. Le remplacement ultérieur par les graines 207, 211 et 212 ne l'efface pas : il évite seulement qu'il se reproduise.
   - (b) Une première série `run_rl.py --quick` (5 graines, T = 500) puis une première exécution complète, avant la seconde série dont viennent les CSV actuels (point 4).
   - Le réglage d'alpha et d'eps n'a utilisé que les graines 1000 à 1029.
4. **Ajout après exécution (descriptif, exploratoire).** Colonne `regret_par_tour_2e_moitie_median` (pente du regret sur les tours 2 501 à 5 000), ajoutée après la première exécution complète pour comparer la pente tardive au repère de la meilleure approximation linéaire. Le script a été relancé en entier (seconde série) : les résultats de la famille de 3 comparaisons sont inchangés (mêmes graines, déterministe).
5. **Corrections après relecture indépendante (2026-12-03), sans nouvelle exécution du bandit ni changement de chiffre.** Formulations d'antériorité ramenées à « selon l'agent, non vérifiable » ; « principal » remplacé par « environnement de référence, exploratoire » (titres des figures régénérées depuis les CSV) ; ajout de la phrase « la part non linéaire réduit l'avantage de LinUCB » et de la section sur la queue de distribution de LinUCB ; la « perte de la meilleure approximation linéaire » n'est plus appelée plancher ; chiffres du plan alignés sur le CSV (point 1) ; usage des graines 7, 11 et 12 rapporté (point 3) ; tests ajoutés pour l'apprentissage sur la récompense bruitée, l'oracle construit par `make_agents`, l'indépendance du bruit entre actions, l'épisode partagé dans `_campaign_job`, les graines de réglage disjointes de la campagne et des générateurs d'exploration distincts par agent.
