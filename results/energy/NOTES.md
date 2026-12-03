# Application smart city – planification énergétique d'un quartier – NOTES

## Plan fixé avant exécution (ne pas modifier)

Rédigé par le team lead le 2026-12-03 vers 23 h 35, avant toute écriture de code ou exécution du module énergie. Ce plan est committé avant le lancement de l'agent energie ; l'historique git en fait foi (le commit du plan doit précéder tout fichier de résultats de `results/energy/`). Toute déviation doit être signalée dans une section séparée, sans réécrire celle-ci.

Toutes les données sont **SYNTHÉTIQUES** : aucun paramètre n'est calibré sur des données réelles (en particulier aucune donnée marocaine). Les unités monétaires (u.m.) sont fictives ; rien n'est affirmé sur des tarifs réels.

### Problème
- Horizon : 24 pas d'une heure. Variables : p_t, puissance de la batterie en kW (p_t > 0 : charge ; p_t < 0 : décharge), p_t ∈ [−Pmax, Pmax].
- Niveau de charge : E_{t+1} = E_t + η_c·max(p_t, 0) − max(−p_t, 0)/η_d (pas d'une heure). Contraintes : 10 % ≤ E_t/E ≤ 90 % pour tout t ; E_24 ≥ E_0.
- Réseau : g_t = charge_t − solaire_t + p_t. Coût : Σ_t [ prix_achat_t·max(g_t, 0) − prix_revente·max(−g_t, 0) ].
- Version A : coût ci-dessus (linéaire par morceaux). Référence exacte : `scipy.optimize.linprog`, avec variables de charge et de décharge séparées.
- Version B : coût A + c_deg·Σ_t p_t² (dégradation). Référence : SLSQP (scipy), **optimum local non garanti global**, indiquée comme telle ; on retient le meilleur de plusieurs démarrages fixés a priori (dont la solution A et p = 0).

### Paramètres (hypothèses, non calibrées)
| Paramètre | Valeur |
|---|---|
| Capacité E | 200 kWh |
| Pmax | 50 kW |
| η_c = η_d | 0,95 |
| E_0 | 50 % de E |
| Charge | base 40 kW + bosse 30 kW centrée 8 h (σ 1,5 h) + bosse 50 kW centrée 20 h (σ 2 h), bruit multiplicatif N(1 ; 0,05²) par heure |
| Solaire | cloche gaussienne, pic 80 kW à 13 h, σ 3 h, nulle hors 6 h–20 h, multipliée par un facteur de nuages U(0,3 ; 1) par scénario |
| Tarif d'achat | creuse 0 h–7 h : 0,08 ; pleine 7 h–18 h et 22 h–24 h : 0,15 ; pointe 18 h–22 h : 0,25 u.m./kWh |
| Prix de revente | 0,05 u.m./kWh (inférieur à tout prix d'achat) |
| c_deg (version B) | 0,0005 u.m./kW² par heure |
| Pénalité | λ = 10 u.m. par kWh de violation (somme des dépassements des bornes de niveau, et du déficit E_0 − E_24 s'il est positif), linéaire, ajoutée au coût. Fixée a priori : 40 fois le prix d'achat maximal, pour qu'une violation ne soit jamais rentable. Jamais réglée après avoir vu des résultats. |

Une solution est dite **non réalisable** si une violation dépasse 1e-6 kWh ; on compte les solutions non réalisables par algorithme.

### Scénarios et algorithmes
- 30 scénarios, un par graine (0 à 29), tirés par un générateur `np.random.default_rng` dédié au scénario, distinct de celui de l'algorithme ; scénario identique pour tous les algorithmes à graine égale.
- Budget : 20 000 évaluations de l'objectif pénalisé, identique pour tous les algorithmes stochastiques ; graine de l'algorithme = graine du scénario.
- Algorithmes : **GWO** = `gwo_optimize` (30 loups, a linéaire de 2 à 0) ; **GWO + contrôleur** = `gwo_optimize` (30 loups) avec `controller=HMMFuzzyController()` du module contrôle (une seule meute : seule la sortie a est utilisée, le taux de migration est sans effet) ; **PSO** = `pso_optimize` ; **RS** = `random_search` ; **règle simple** (charger à Pmax pendant les heures creuses jusqu'à 90 %, décharger pendant la pointe jusqu'à 10 %, sous contrainte E_24 ≥ E_0) ; **aucune batterie** (p = 0) ; **solveur** (linprog en A, SLSQP en B).

### Mesure principale
Écart relatif au coût de référence : (C_alg − C_ref)/|C_ref|, où C_alg est l'objectif pénalisé de la solution renvoyée et C_ref le coût de la référence (linprog en A, SLSQP en B). En B, un écart négatif est possible (référence locale) et sera rapporté tel quel.

### Famille de comparaisons principales (confirmatoire)
1. GWO vs PSO, version A
2. GWO vs PSO, version B
3. GWO + contrôleur vs GWO, version A
4. GWO + contrôleur vs GWO, version B

Soit **4 tests** : Wilcoxon apparié par scénario (méthode de Pratt) sur l'écart relatif, **Holm sur ces 4 tests**, seuil 0,05 ; taille d'effet rang-bisériale signée (sens explicite) ; nombre de scénarios gagnés par chaque algorithme.

### Statut du reste
Tout le reste est **exploratoire** : comparaisons avec RS, règle simple, aucune batterie ; comptes de solutions non réalisables ; temps de calcul ; et le **test du biais vers l'origine** : même problème écrit (i) avec « batterie inactive » au centre du domaine (p ∈ [−Pmax, Pmax]) et (ii) avec le domaine décalé de 40 % de Pmax (variable u = p + 0,4·Pmax, u ∈ [−0,6·Pmax, 1,4·Pmax], même ensemble réalisable), version A, GWO et PSO, 30 scénarios ; on rapporte l'écart de performance entre les deux écritures pour chaque algorithme.

Si le temps manque, l'application est réduite à la version A seule ; cela sera écrit ici dans une section « Déviations » et dans PROGRESS.md.

---

## Exécution (agent energie) – données SYNTHÉTIQUES

Toutes les données de ce module sont **SYNTHÉTIQUES** (aucune calibration sur des données réelles ; u.m. fictives). Les conclusions portent sur ce problème jouet et ne démontrent **aucun gain réel**.

- Code : `loupgris/energy.py`, `tests/test_energy.py`, `experiments/run_energy.py`.
- Commande : `.venv/bin/python -B experiments/run_energy.py --workers 5` (mode complet, protocole du plan : 30 scénarios, graines 0 à 29, budget 20 000, versions A et B). Mode `--quick` : graines 1000 à 1002 (hors graines du plan), budget 2 000, sorties dans `results/energy/quick/`, non confirmatoire.
- Durées mesurées : `--quick` 9,1 s ; mode complet 143,8 s au total sur 5 processus (300 runs stochastiques + 30 références). Temps médian d'un run (budget 20 000) : 0,9 à 1,7 s ; linprog 0,02 s ; SLSQP (4 démarrages) 12 s (`durees.csv`). Le budget de 10 min est respecté : **aucune réduction du protocole**.
- Empreintes sha256 des modules réutilisés au moment des runs (`empreintes_code.csv`) :
  - `loupgris/controller.py` 3a5258f3c0d6a09250fd793f5a8aac6c89d9f001daf27d41ecec9b0107ce0b03
  - `loupgris/fuzzy.py` 21091f31fa494f246aee23d7cc3a0761afd4ccc2a7e97cc6ec505d6a89904f6c
  - `loupgris/hmm.py` 776c1a462d81d5b9440d0b6e297a91fd469018a503283b603ed9282e6935b0eb
  - `loupgris/gwo.py` f8eaad28dd15570c3622f326357ea6d00d5bd207e0f00856ba12f1d9de0701d7
  - `loupgris/energy.py` 1e3b3734f49e89593c046128d7eb889be6430ec28e16e00f0fe34170ed1c7f66
- Fichiers : `runs_par_scenario.csv` (un run par ligne), `solutions.csv` (les 24 p_t de chaque solution), `references.csv`, `famille_principale.csv`, `ecarts_resume.csv`, `non_realisables.csv`, `tests_exploratoires.csv`, `biais_origine.csv`, `durees.csv`, `empreintes_code.csv` ; figures `ecarts_boites.png`, `profil_scenario.png` (scénario 0), `biais_origine.png`. Chaque CSV porte la colonne `donnees = SYNTHÉTIQUE`, chaque figure l'étiquette « SYNTHÉTIQUE ».

### Tableau des hypothèses (toutes SYNTHÉTIQUES, non calibrées)
| Élément | Hypothèse retenue |
|---|---|
| Horizon | 24 pas d'une heure ; valeur horaire évaluée à h = t (début du pas), t = 0..23 |
| Batterie | E = 200 kWh, Pmax = 50 kW, η_c = η_d = 0,95, E_0 = 100 kWh, 20 ≤ E_t ≤ 180 kWh pour t = 1..24, E_24 ≥ E_0 |
| Convention de signe | p_t > 0 charge (augmente g_t et E), p_t < 0 décharge |
| Charge | 40 + 30·exp(−(h−8)²/(2·1,5²)) + 50·exp(−(h−20)²/(2·2²)) kW, × N(1 ; 0,05²) indépendant par heure |
| Solaire | 80·exp(−(h−13)²/(2·3²)) kW, nul si h < 6 ou h > 20, × nuages U(0,3 ; 1) par scénario |
| Tarifs | achat 0,08 (t < 7), 0,25 (18 ≤ t < 22), 0,15 sinon ; revente 0,05 u.m./kWh |
| Dégradation (B) | 0,0005 u.m./kW² par heure |
| Pénalité | λ = 10 u.m./kWh × (dépassements des bornes de niveau + déficit E_0 − E_24) ; non réalisable si un terme > 1e-6 kWh |
| Générateur des scénarios | `np.random.default_rng((20261203, graine))`, distinct de `default_rng(graine)` des algorithmes ; tirage : nuages puis 24 bruits |
| Règle simple | creuses (t < 7) : charge min(Pmax, (180 − E)/η_c) ; pointe : décharge jusqu'à max(20 kWh, E_0) = 100 kWh, car aucune recharge n'est prévue après la pointe et E_24 ≥ E_0 est imposé ; 0 ailleurs |
| Référence A | `linprog` (HiGHS), variables p⁺, p⁻ ∈ [0, Pmax], g⁺, g⁻ ≥ 0 ; exact par convexité (revente < achat) |
| Référence B | SLSQP sur la formulation lisse x = (p⁺, p⁻, z), z ≥ achat·g, z ≥ revente·g ; 4 démarrages fixés a priori : solution A, p = 0, règle simple, 0,5 × solution A ; meilleur objectif pénalisé retenu ; **optimum local non garanti global** |
| Algorithmes | GWO (`gwo_optimize`, 30 loups) ; GWO + contrôleur (`gwo_optimize` + `HMMFuzzyController()`, seul a est utilisé) ; PSO (`pso_optimize`, réglages par défaut) ; RS (`random_search`) ; budget 20 000 ; graine de l'algorithme = graine du scénario |

### Vérifications des références (`references.csv`)
- linprog : 30/30 réalisables, violation ≤ 1e-13 kWh, coût recalculé par la formule = optimum du solveur ; **aucune charge et décharge simultanées** (max min(p⁺, p⁻) = 0 sur les 30 scénarios), ni achat et revente simultanés.
- SLSQP : 30/30 réalisables. Les démarrages ne convergent pas tous au même point : l'écart entre le pire et le meilleur démarrage atteint 4,62 u.m. (7 scénarios sur 30 au-delà de 1e-6) ; le démarrage retenu est p = 0 dans 21 cas, la règle simple 4, la solution A 3, 0,5 × solution A 2. Le multi-démarrage est donc utile. Contrôle ponctuel hors script (scénarios 0, 2, 9, 15) avec `trust-constr` sur la même formulation : même optimum à 2e-6 u.m. près. La référence B reste présentée comme un optimum local.
- Aucun algorithme n'a d'écart négatif en version B (minimum observé +0,34 %).

### Famille principale (confirmatoire, 4 tests, Wilcoxon de Pratt apparié par scénario, Holm sur 4)
Mesure : écart relatif (C_alg − C_ref)/|C_ref|. r = rang-bisériale signée de d = a − b : **r > 0 signifie que b a les plus petits écarts (b meilleur)**.

| Test (a vs b) | p brute | p Holm(4) | r signé | médiane(a − b) | scénarios gagnés a / b | Conclusion à 0,05 |
|---|---|---|---|---|---|---|
| GWO vs PSO, A | 0,00123 | 0,0037 | +0,65 | +1,06 pt | 11 / 19 | PSO meilleur (significatif) |
| GWO vs PSO, B | 0,0327 | 0,0654 | +0,45 | +0,35 pt | 13 / 17 | non significatif après Holm (tendance PSO) |
| GWO + contrôleur vs GWO, A | 0,00067 | 0,0027 | +0,68 | +1,14 pt | 6 / 24 | **le contrôleur dégrade** le GWO (significatif) |
| GWO + contrôleur vs GWO, B | 0,0636 | 0,0654 | +0,39 | +0,27 pt | 13 / 17 | non significatif (tendance défavorable au contrôleur) |

(pt = point de pourcentage d'écart relatif.) Résultats défavorables au GWO et au contrôleur, rapportés tels quels. Remarque : le 4e test et le test du biais GWO (exploratoire) ont la même p et le même r ; ce sont des données différentes (vérifié) qui donnent la même statistique de Wilcoxon W = 142, coïncidence de rangs.

### Écarts relatifs à la référence (exploratoire ; 30 scénarios ; `ecarts_resume.csv`)
| Algorithme | A : médiane [Q1 ; Q3] | B : médiane [Q1 ; Q3] |
|---|---|---|
| GWO | 2,22 % [0,66 ; 3,30] | 1,85 % [1,44 ; 3,53] |
| GWO + contrôleur | 3,21 % [1,99 ; 5,79] | 2,35 % [1,64 ; 3,81] |
| PSO | 1,16 % [0,94 ; 1,45] | 1,58 % [1,32 ; 1,88] |
| RS | 10,79 % [8,64 ; 13,75] | 12,22 % [10,04 ; 14,81] |
| règle simple | 4,86 % [4,19 ; 9,77] | 3,48 % [2,94 ; 7,27] |
| aucune batterie | 13,58 % [12,25 ; 19,74] | 9,54 % [8,56 ; 14,07] |

Tests exploratoires (`tests_exploratoires.csv`, p brutes et Holm sur cette famille exploratoire de 16 tests) : GWO et PSO battent RS dans 30 scénarios sur 30 en A et en B ; GWO, PSO et GWO + contrôleur battent la règle simple dans 29 ou 30 scénarios sur 30 en A et en B ; la règle simple bat « aucune batterie » 30/30 ; RS bat « aucune batterie » 30/30 en A mais perd 23/30 en B (la dégradation pénalise les profils aléatoires). Gains des métaheuristiques sur la règle simple : 2 à 4 points d'écart relatif en médiane, sur données SYNTHÉTIQUES.

### Solutions non réalisables (violation > 1e-6 kWh ; `non_realisables.csv`)
| Algorithme | A | B |
|---|---|---|
| GWO | 0/30 | 0/30 |
| GWO + contrôleur | 0/30 | 3/30 (scénarios 19, 23, 26 ; violation 0,0079, 9e-5, 9e-5 kWh) |
| PSO | 0/30 | 0/30 |
| RS | 1/30 (scénario 19 ; 0,042 kWh) | 0/30 |
| règle simple, aucune batterie, linprog, SLSQP | 0/30 | 0/30 |

Ces violations sont minimes et pénalisées (λ = 10), donc incluses dans l'objectif comparé ; un solveur classique n'en produit aucune.

### Test du biais vers l'origine (exploratoire ; version A ; `biais_origine.csv`, `biais_origine.png`)
Écart relatif à linprog, écriture centrée (p ∈ [−50, 50]) contre décalée (u = p + 20 ∈ [−30, 70], même ensemble réalisable) :

| Algorithme | centrée : médiane [Q1 ; Q3] | décalée : médiane [Q1 ; Q3] | décalée − centrée : médiane [Q1 ; Q3] | scénarios pires / meilleurs en décalé | p brute (Wilcoxon) | r |
|---|---|---|---|---|---|---|
| GWO | 2,22 % [0,66 ; 3,30] | 3,33 % [2,41 ; 4,96] | +0,88 pt [−0,74 ; +2,91] | 18 / 12 | 0,064 | +0,39 |
| PSO | 1,16 % [0,94 ; 1,45] | 1,16 % [0,94 ; 1,45] | 0 (|diff| ≤ 1,6e-14) | – | sans objet | – |

- GWO : l'écriture décalée dégrade la médiane d'environ 1 point et supprime les très bons runs (centré : 9 scénarios sous 0,7 % ; décalé : minimum 0,95 %). L'optimum linprog contient beaucoup de p_t = 0 (batterie inactive aux heures sans arbitrage), point qui est l'origine dans l'écriture centrée ; c'est cohérent avec le biais connu du GWO vers l'origine (Niu et al. 2019), mais la différence n'est **pas significative** (p brute 0,064, exploratoire) : on ne conclut pas.
- PSO : l'initialisation uniforme, la mise à jour et l'écrêtage du PSO sont invariants par translation ; les deux écritures donnent les mêmes trajectoires au bruit d'arrondi près (|diff| ≤ 1,6e-14). Le Wilcoxon calculé sur ce bruit d'arrondi (p = 0,11 dans `tests_exploratoires.csv`) **n'a aucun sens** et ne doit pas être interprété.

### Conclusion
- Sur ce problème, **un solveur classique reste préférable** : linprog donne l'optimum exact de la version A en 0,02 s, sans aucune violation ; aucune métaheuristique ne l'atteint (meilleur cas observé 0,3 % au-dessus) avec 20 000 évaluations (≈ 1 à 2 s). En B, SLSQP multi-démarrages fait mieux que tous les algorithmes dans 30 scénarios sur 30.
- Parmi les métaheuristiques, PSO est meilleur que GWO en A (Holm significatif) ; le contrôleur HMM-flou **dégrade** le GWO en A (Holm significatif) ; en B, rien n'est significatif après Holm.
- Les résultats portent uniquement sur des **données SYNTHÉTIQUES** ; **aucun gain réel n'est démontré**, ni sur des tarifs réels, ni sur une vraie batterie.

### Déviations
Aucune déviation du protocole : 30 scénarios, budget 20 000, versions A et B, famille de 4 tests avec Holm(4), tous exécutés. Précisions d'implémentation (non prévues explicitement par le plan, fixées avant l'exécution complète) :
1. Valeurs horaires évaluées au début du pas (h = t) ; tarif « creuse 0 h–7 h » = t ∈ {0..6}, « pointe 18 h–22 h » = t ∈ {18..21}.
2. Contraintes de niveau imposées sur E_1..E_24 (E_0 = 100 kWh les vérifie).
3. Règle simple : plancher de décharge en pointe = max(10 % E, E_0) = 100 kWh, seule façon de garantir E_24 ≥ E_0 sans recharge après la pointe.
4. Démarrages SLSQP fixés a priori : solution A, p = 0, règle simple, 0,5 × solution A.
5. « Non réalisable » : au moins un terme de violation (borne basse, borne haute à un pas, déficit final) > 1e-6 kWh.
6. Le mode `--quick` utilise les graines 1000 à 1002 pour ne pas regarder les scénarios du plan avant le run complet.
7. Le mode complet a été lancé une première fois puis arrêté après environ 1 minute, avant toute écriture de résultat, pour corriger la mise en page des figures (titre tronqué, dernier pas des courbes en escalier) ; aucun résultat de ce premier lancement n'a été lu ni conservé. Le run retenu est le second, complet.

### Limites
- Données entièrement SYNTHÉTIQUES, profils et prix arbitraires, u.m. fictives ; un seul jour, sans incertitude de prévision (charge et solaire connus à l'avance) : les écarts mesurés ne disent rien d'un quartier réel.
- La référence B est un optimum local (SLSQP) ; les démarrages divergent jusqu'à 4,6 u.m. Le contrôle par `trust-constr` ne couvre que 4 scénarios.
- Le problème A est un programme linéaire de 96 variables : c'est un cas où les métaheuristiques n'ont pas d'intérêt pratique ; l'exercice sert de banc d'essai avec optimum connu, pas de démonstration d'utilité.
- La pénalité λ = 10 fixée a priori laisse passer des violations minimes (≤ 0,042 kWh) qui restent dans l'objectif ; un autre traitement des contraintes (réparation, projection) changerait sans doute les écarts.
- Réglages par défaut des algorithmes (30 individus, aucun réglage), un seul budget (20 000) ; le contrôleur HMM-flou a été conçu pour un autre contexte (benchmarks, multi-meutes) et n'est utilisé ici que par sa sortie a.
- Le test du biais ne porte que sur un décalage (40 % de Pmax) et reste exploratoire.
