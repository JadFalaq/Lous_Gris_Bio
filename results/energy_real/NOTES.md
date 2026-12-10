# Application énergie sur données réelles ouvertes – NOTES

## Plan fixé avant exécution (ne pas modifier)

Rédigé par le team lead le 2026-12-04, après la phase d'acquisition des données (téléchargement, conversions d'unités, statistiques descriptives) et AVANT toute exécution d'un algorithme d'optimisation (GWO, PSO, RS, règle, linprog, SLSQP) sur ces scénarios. Ce plan est committé avant les résultats ; l'historique git en fait foi. Toute déviation sera signalée dans une section séparée, sans réécrire celle-ci. L'étude synthétique `results/energy/` reste l'étude préliminaire et n'est pas modifiée.

### Données (réelles, ouvertes ; voir `scripts/fetch_energy_data.py`)
- Solaire : PVGIS 5.3 (Commission européenne, JRC), https://re.jrc.ec.europa.eu/api/v5_3/seriescalc, Casablanca 33,5883 N ; 7,6114 W, base PVGIS-SARAH3, 2011–2014, 1 kWc, Si cristallin, pose libre, angles optimaux (32°, azimut 3°), pertes 14 %. ESTIMATIONS SATELLITAIRES, pas des mesures.
- Consommation : « SmartMeter Energy Consumption Data in London Households » (UK Power Networks, Low Carbon London), https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households, licence CC BY 4.0, parties LCL-June2015v2_0 à _9 (274 foyers, tarif « Std », 2011–2014, kWh par demi-heure). Foyers de LONDRES, pas de Casablanca.
- Tarif : la grille résidentielle vérifiée sur source officielle (Redal, Rabat-Salé, 2023) est plate par tranches mensuelles, sans prix horaire. Il n'existe donc pas de prix horaire résidentiel : **la formulation est l'autoconsommation** (achat plat, revente moins chère). Aucun tarif horaire n'est inventé.

### Hypothèses (fixées a priori)
| Paramètre | Valeur | Statut |
|---|---|---|
| Quartier | N = 100 foyers-jours réels tirés sans remise parmi les foyers valides ce jour-là | hypothèse de construction |
| Couplage charge–solaire | charge de Londres et solaire de Casablanca du **même jour calendaire** (même année), chacune à l'heure locale de sa ville | HYPOTHÈSE (deux villes, deux climats) |
| Puissance PV | 120 kWc (≈ 51 % de la consommation moyenne) | hypothèse de dimensionnement |
| Batterie | E = 200 kWh, Pmax = 50 kW, η_c = η_d = 0,95, niveau 10–90 %, E_0 = 50 %, E_24 ≥ E_0 | HYPOTHÈSE (aucune batterie réelle) |
| Prix d'achat | 1,07689 DH/kWh HT, plat (tranche 211–310 kWh/mois de la grille Redal 2023, appliquée à Casablanca) | HYPOTHÈSE |
| Prix de revente | 0,18 DH/kWh (tarif ANRE 04/26 de l'excédent hors pointe, défini pour la moyenne tension ; aucun tarif fixé en basse tension) | HYPOTHÈSE |
| c_deg (version B) | 0,0036 DH/kW² par heure (valeur de l'étude synthétique, 0,0005, mise à l'échelle par le rapport des prix d'achat 1,077/0,15) | HYPOTHÈSE |
| Pénalité | λ = 50 DH par kWh de violation (≈ 46 fois le prix d'achat), linéaire, fixée a priori, jamais réglée | choix de méthode |

Une solution est non réalisable si une violation dépasse 1e-6 kWh ; on les compte.

### Problèmes
- Version A : coût = Σ_t [1,07689·max(g_t, 0) − 0,18·max(−g_t, 0)], g_t = charge_t − solaire_t + p_t, dynamique et contraintes de l'étude synthétique (`loupgris/energy.py`). Référence exacte : `linprog` (variables de charge et de décharge séparées).
- Version B : coût A + c_deg·Σ p_t². Référence : SLSQP (plusieurs démarrages fixés a priori, dont la solution A et p = 0), présentée comme référence locale ; un TEST du dépôt vérifie qu'avec c_deg = 0 SLSQP retrouve le coût linprog.

### Scénarios
- 30 journées réelles : 8 en hiver (DJF), 7 au printemps (MAM), 7 en été (JJA), 8 en automne (SON), tirées sans remise parmi les dates ayant au moins 100 foyers valides et une journée PV locale de 24 h, par `np.random.default_rng(20261204)` ; scénario i (0 à 29) : foyers tirés par `np.random.default_rng((20261204, i))`. Les journées de 23 ou 25 h sont exclues.
- Scénario identique pour tous les algorithmes ; graine de l'algorithme = indice du scénario.

### Algorithmes (même budget : 20 000 évaluations)
GWO (`gwo_optimize`, 30 loups) ; GWO + contrôleur (`gwo_optimize` + `HMMFuzzyController`) ; PSO ; RS ; règle gloutonne d'autoconsommation (charger le surplus, décharger la demande nette, avec une réserve pour finir à E_0 ; définition exacte documentée avant toute exécution) ; aucune batterie ; référence (linprog en A, SLSQP en B).

### Mesure principale
Écart relatif de l'objectif pénalisé à la référence : (C_alg − C_ref)/|C_ref|.

### Famille de comparaisons principales (confirmatoire)
1. GWO vs PSO, version A
2. GWO vs PSO, version B
3. GWO + contrôleur vs GWO, version A
4. GWO + contrôleur vs GWO, version B

Soit **4 tests** : Wilcoxon apparié par scénario (Pratt), **Holm sur ces 4**, seuil 0,05 ; rang-bisériale signée ; scénarios gagnés.

### Attente déclarée avant exécution
Avec un prix d'achat plat, il n'y a pas d'arbitrage temporel : on s'attend à ce que la règle gloutonne soit très proche de l'optimum linprog et à ce que les métaheuristiques n'apportent rien par rapport à elle. Ce résultat, s'il se produit, sera rapporté tel quel.

### Statut du reste
Tout le reste est **exploratoire** : écarts de RS, de la règle et de « aucune batterie » ; solutions non réalisables ; temps de calcul ; sensibilité au prix de revente (0 et 0,21 DH/kWh, version A) ; test du biais vers l'origine (domaine décalé de 40 % de Pmax, version A, GWO et PSO) ; répartition par saison.

Limites déjà connues : quartier simulé à partir de foyers réels londoniens ; aucune batterie réelle ; consommation d'un autre pays ; solaire estimé par satellite ; tarifs hypothétiques ; aucun gain réel démontré ; un solveur classique reste préférable.

## Choix d'implémentation fixés avant exécution (ajouté par le sous-agent `energie`, avant tout lancement d'algorithme)

Section écrite AVANT d'exécuter la règle gloutonne, linprog, SLSQP ou une métaheuristique sur ces scénarios. Elle précise le plan sans le modifier.

### Règle gloutonne d'autoconsommation (définition exacte, figée)
Notations : net_t = charge_t − solaire_t (kW sur 1 h = kWh), E le niveau courant (E = E_0 = 100 kWh au départ), e_min = 20, e_max = 180 kWh, Pmax = 50 kW, η_c = η_d = 0,95.
Réserve de fin de journée au pas t : F_t = max(e_min, E_0 − η_c · Σ_{s=t+1..23} min(Pmax, max(−net_s, 0))), c'est-à-dire le niveau sous lequel on ne décharge pas, parce que les surplus FUTURS de la journée (chargés au plus à Pmax) ne suffiraient plus à revenir à E_0.
Pour t = 0..23 :
- si net_t < 0 (surplus) : p_t = min(Pmax, −net_t, (e_max − E)/η_c) (charge du surplus seulement, jamais depuis le réseau) ;
- si net_t > 0 (demande nette) : p_t = −min(Pmax, net_t, max(E − F_t, 0)·η_d) (décharge de la demande nette seulement, jamais vers le réseau) ;
- sinon p_t = 0 ;
puis E ← E + η_c max(p_t, 0) − max(−p_t, 0)/η_d.
La règle connaît les profils de la journée (même information que l'optimiseur : prévision parfaite). Elle ne sera plus modifiée après avoir vu un résultat.

### Autres choix
- Ordre des tirages des dates : un seul générateur `np.random.default_rng(20261204)`, saisons dans l'ordre DJF (8), MAM (7), JJA (7), SON (8) ; pour chaque saison, `rng.choice` sans remise parmi les dates éligibles de la saison triées chronologiquement. Les 30 dates sont ensuite triées chronologiquement et numérotées i = 0..29 ; scénario i : foyers tirés par `np.random.default_rng((20261204, i))` (`energy_real.build_day`), PV 120 kWc.
- Dates éligibles : au moins 100 foyers « Std » ayant une journée locale (Europe/London) de 24 h complète, et une journée PV locale (Africa/Casablanca) de 24 h. Saison météorologique de la date calendaire.
- Prix et paramètres repris de `loupgris/energy.py` par la dataclass `Scenario` (prix d'achat plat = vecteur constant 1,07689 ; revente 0,18 ; E, Pmax, η, bornes, E_0 inchangés). `c_deg` (0,0036) et λ (50) sont des paramètres de `loupgris/energy_real.py`, car ce sont des constantes de module dans `energy.py`, que l'on ne modifie pas. Dynamique, violation, réalisabilité (1e-6 kWh) et linprog sont ceux de `energy.py`.
- SLSQP (version B) : même formulation que `energy.py` avec c_deg paramétré ; démarrages fixés a priori : solution A (linprog), p = 0, règle gloutonne, 0,5 × solution A. (La « règle simple » de `energy.py`, fondée sur les heures creuses et de pointe, ne fait rien sous un prix plat : elle est remplacée par la règle gloutonne comme démarrage.)
- Graine de chaque algorithme = indice i du scénario ; budget 20 000 évaluations ; GWO 30 loups ; PSO et RS avec leurs paramètres par défaut de `baselines.py`.
- Sensibilité au prix de revente (exploratoire, version A) : linprog, règle gloutonne, aucune batterie, GWO et PSO, revente 0 et 0,21 DH/kWh, mêmes 30 scénarios.
- Biais (exploratoire) : version A, GWO et PSO, variable u = p + 0,4 Pmax dans [−0,6 Pmax ; 1,4 Pmax] (comme `energy.py`).
- Mode `--quick` : 3 scénarios (i = 0, 1, 2), budget 2 000, sorties dans `results/energy_real/quick/`, non confirmatoire.

## Résultats (exécution du 2026-12-04, protocole complet du plan)

DONNÉES RÉELLES OUVERTES (PVGIS, LCL) + HYPOTHÈSES. Quartier SIMULÉ à partir de foyers londoniens réels ; aucune batterie réelle ; tarifs HYPOTHÈSES. Commande : `.venv/bin/python -B experiments/run_energy_real.py --workers 7` (journal non versionné). Tous les fichiers de résultats sont horodatés après le commit du plan 2827d28 (09:48:55 UTC) : runs à 09:55-09:57 UTC, mode quick à 09:54 UTC. Protocole complet : 30 scénarios, versions A et B, budget 20 000 ; pas de protocole réduit.

### Scénarios (`scenarios.csv`, `scenarios_profils.csv`)
30 journées (8 DJF, 7 MAM, 7 JJA, 8 SON) du 27/01/2012 au 18/01/2014, 100 foyers chacune, PV 120 kWc. Consommation 723 à 1 413 kWh/j ; PV 94 à 716 kWh/j ; surplus (Σ max(solaire − charge, 0)) de 0 à 354 kWh/j. Deux journées d'hiver (scénarios 0 et 12) n'ont AUCUN surplus : la batterie y est inutile (optimum p = 0).

### Famille principale (4 tests, Wilcoxon apparié Pratt, Holm sur 4 ; r signé = rang-bisériale de a − b, négatif = a meilleur)
| Test | p brute | p Holm(4) | r signé | scénarios gagnés a / b | Conclusion |
|---|---|---|---|---|---|
| GWO vs PSO, A | 0,084 | 0,084 | −0,36 | 22 / 8 | non significatif |
| GWO vs PSO, B | 0,0016 | 0,0063 | +0,64 | 8 / 22 | PSO meilleur |
| GWO+contrôleur vs GWO, A | 0,0020 | 0,0063 | +0,63 | 9 / 21 | GWO seul meilleur (le contrôleur dégrade) |
| GWO+contrôleur vs GWO, B | 0,0040 | 0,0081 | +0,59 | 7 / 23 | GWO seul meilleur (le contrôleur dégrade) |

### Écarts relatifs à la référence (médiane [Q1 ; Q3], 30 scénarios ; A : linprog exact ; B : SLSQP, optimum local)
| Algorithme | Version A | Non réal. A | Version B | Non réal. B |
|---|---|---|---|---|
| GWO | 0,60 % [0,32 ; 1,15] | 0 | 2,30 % [0,71 ; 3,82] | 0 |
| GWO + contrôleur | 1,35 % [0,71 ; 2,11] | 2 | 3,53 % [1,83 ; 5,26] | 1 |
| PSO | 1,24 % [0,62 ; 1,73] | 2 | 1,34 % [0,27 ; 2,57] | 1 |
| RS | 16,2 % [9,4 ; 29,3] | 1 | 22,4 % [13,5 ; 37,8] | 1 |
| Règle gloutonne | 0,00 % (|écart| ≤ 1,4e-14 sur les 30) | 0 | 3,17 % [1,49 ; 5,60] | 0 |
| Aucune batterie | 25,9 % [14,2 ; 38,7] | 0 | 20,7 % [11,8 ; 31,4] | 0 |

Coût médian (version A) : linprog = règle gloutonne = 513,0 DH/j ; GWO 534,7 ; PSO 521,6 ; aucune batterie 645,6 DH/j (montants HYPOTHÉTIQUES).
Solutions non réalisables (violation > 1e-6 kWh) : violations faibles (≤ 0,013 kWh) pour GWO + contrôleur et PSO ; RS jusqu'à 0,44 kWh (A) et 0,23 kWh (B). λ = 50 n'élimine donc pas toutes les violations.

### Écart entre la règle gloutonne et l'optimum (EXPLORATOIRE : hors famille confirmatoire)
Version A : la règle gloutonne atteint l'optimum linprog sur les 30 scénarios (écarts de l'ordre de 1e-14, arrondi numérique). C'est l'attente déclarée avant exécution : sous un prix d'achat plat, chaque kWh de surplus stocké puis restitué rapporte 1,07689·η_c·η_d − 0,18 > 0 quelle que soit l'heure ; il n'y a aucun arbitrage temporel, et une règle simple suffit. Les métaheuristiques ne battent jamais la règle en A (0/30 pour GWO, PSO et GWO + contrôleur).
Version B (c_deg > 0) : la règle n'est plus optimale (médiane 3,2 %) ; GWO (24/30) et PSO (26/30) font mieux qu'elle, GWO + contrôleur ne s'en distingue pas (p brute = 0,73). Toutes ces comparaisons avec la règle sont exploratoires (Holm sur la famille exploratoire, `tests_exploratoires.csv`). SLSQP reste meilleur que tous.

### Exploratoire
- Tests exploratoires (Holm sur 16 tests exploratoires, `tests_exploratoires.csv`) : GWO et PSO battent RS sur 30/30 scénarios (A et B) ; la règle bat « aucune batterie » sur 28/30 (2 égalités : journées sans surplus).
- Biais vers l'origine (version A, domaine décalé de 40 % de Pmax) : GWO se DÉGRADE en écriture décalée (médiane 0,60 % → 1,56 %, pire sur 26/30, p brute 3e-4, r = +0,72) ; PSO est inchangé (médiane 1,24 % dans les deux écritures). Les décomptes du test de biais du PSO (13 scénarios meilleurs / 15 pires en écriture décalée, p brute 0,61, dans `biais_origine.csv` et `tests_exploratoires.csv`) portent sur du bruit d'arrondi : |objectif décalé − objectif centré| ≤ 4,5e-11 DH sur les 30 scénarios. Ils sont sans objet ; le CSV n'est pas modifié. Interprétation : l'optimum contient beaucoup de p_t = 0 (heures sans surplus ni réserve à utiliser ; journées d'hiver sans surplus où l'optimum est p = 0 exactement) ; le biais du GWO vers l'origine l'avantage dans l'écriture centrée. L'avance de GWO sur PSO en version A (non significative) est compatible avec ce biais, comme dans l'étude synthétique (dégradation du GWO en écriture décalée : p brute 3,1e-4, p Holm exploratoire 1,3e-3).
- Saisons (médianes, version A) : GWO 0,60 % (DJF), 0,57 % (MAM), 0,83 % (JJA), 0,29 % (SON) ; PSO 0,80 / 1,62 / 1,60 / 0,74 % ; aucune batterie 8,1 / 30,0 / 43,1 / 20,6 %. La batterie compte surtout l'été et au printemps (plus de surplus), et presque pas l'hiver.
- Sensibilité au prix de revente (version A) : linprog médian 526,8 DH (revente 0), 513,0 (0,18), 511,9 (0,21) ; la règle gloutonne reste optimale aux trois prix (écarts ≤ 1,4e-14) ; aucune batterie : 31,2 %, 25,9 %, 25,0 % au-dessus de l'optimum ; GWO 0,62 / 0,60 / 0,70 % ; PSO 1,07 / 1,24 / 1,05 %. Les conclusions ne dépendent pas du prix de revente dans cette plage.
- Références : linprog sans charge et décharge simultanées (max 0) ; SLSQP : 4 démarrages réussis sur 4 dans les 30 scénarios, écart entre démarrages ≤ 6e-10 DH ; avec c_deg = 0, SLSQP retrouve linprog (test du dépôt).

### Durées (7 processus, `durees.csv`)
Chargement des données et construction des scénarios 33,5 s ; 420 runs + 30 références 127,7 s ; total 164 s (mode quick : 41,7 s). Run médian à 20 000 évaluations : GWO 1,5 s, GWO + contrôleur 1,7 s, PSO 1,4 s, RS 1,2 s ; linprog 0,04 s ; SLSQP (4 démarrages) 10,5 s. linprog est environ 40 fois plus rapide qu'un run de GWO et exact ; la règle gloutonne est instantanée et optimale en A.

### Déviations
Aucune déviation au plan. Précisions d'implémentation fixées avant exécution (section ci-dessus) : la « règle simple » de `energy.py` est remplacée par la règle gloutonne comme démarrage SLSQP ; c_deg et λ paramétrés dans `energy_real.py`. Le mode quick (3 scénarios d'hiver, budget 2 000, `quick/`) n'est pas confirmatoire.

### Limites
- Quartier SIMULÉ : 100 foyers réels de LONDRES (2011-2014), consommation d'un autre pays et d'un autre climat (chauffage l'hiver, peu de climatisation), associés au solaire de Casablanca du même jour calendaire.
- Aucune batterie réelle : capacité, puissance, rendements et bornes sont des hypothèses ; aucun vieillissement réel (c_deg est une hypothèse).
- Solaire ESTIMÉ par satellite (PVGIS-SARAH3), pas mesuré.
- Convention horaire de PVGIS (HYPOTHÈSE : la valeur horodatée HH:09 UTC couvre [HH, HH+1) UTC). Contrôle a posteriori : le barycentre UTC de la production 2011-2014, avec chaque valeur placée au milieu de son heure, vaut 12,94 h (12,93 h selon le relecteur), contre un midi solaire moyen vers 12,51 h UTC (longitude 7,61° W). Cela suggère un décalage d'environ 0,4 h : la valeur ressemble plutôt à une valeur centrée vers HH:09-HH:30 qu'à la moyenne de [HH, HH+1). Effet probablement faible (moins d'une demi-heure sur le profil PV), non corrigé, pour ne pas changer les résultats après exécution.
- Tarifs HYPOTHÈSES : grille Redal (Rabat-Salé) 2023 supposée valable à Casablanca ; prix de revente en basse tension non fixé par l'ANRE (valeur de la moyenne tension empruntée) ; plafond annuel de 20 % de la loi 82-21 non modélisé ; TVA ignorée.
- Prévision parfaite des profils de la journée pour tous les algorithmes et pour la règle.
- Aucun gain réel démontré : les économies sont calculées sur un modèle.
- Un solveur classique reste préférable : linprog est exact et plus rapide ; en version A, une règle gloutonne de quelques lignes est déjà optimale ; les métaheuristiques n'apportent rien sur ce problème.

### Sources
Attribution détaillée (licences, fichiers contenant des données dérivées, modifications apportées) : voir `ATTRIBUTION.md` dans ce dossier.
- PVGIS 5.3 — Photovoltaic Geographic Information System (PVGIS) of the European Commission Joint Research Centre, https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en (« Data and calculations based on PVGIS – © European Union, Joint Research Centre » ; conditions vérifiées le 2026-12-10 : « The information provided by PVGIS is free and there are no restrictions on its use », citation de la source demandée, https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/general-information/usage-conditions-data-protection_en) : https://re.jrc.ec.europa.eu/api/v5_3/seriescalc ; documentation https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/getting-started-pvgis/api-non-interactive-service_en
- SmartMeter Energy Consumption Data in London Households (UK Power Networks, Low Carbon London), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) : https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households
- Grille tarifaire Redal 2023 : https://www.redal.ma/sites/g/files/dvc3366/files/document/2023/01/%D8%AC%D8%AF%D9%88%D9%84%20%D8%A7%D9%84%D8%AA%D8%B9%D8%B1%D9%8A%D9%81%D8%A9%202023%20.pdf
- Décision ANRE n° 04/26 (tarif de l'excédent) : https://anre.ma/wp-content/uploads/2026/02/Decision_ANRE_-Tarif_Exceident-Version-FRF.pdf
- Loi n° 82-21 (BO n° 7173 du 27/02/2023, version française BO n° 7400 du 13/05/2025) : https://adala.justice.gov.ma/ (dahir n° 1-23-21)
- Coordonnées : GeoNames 2553604, https://www.geonames.org/2553604

## Antériorité de la règle gloutonne (preuves disponibles, ajouté après relecture)
- La section « Choix d'implémentation fixés avant exécution » ne porte aucune heure, et NOTES.md n'a été committé qu'avec les résultats (commit 6c408ed) : son antériorité ne repose que sur les éléments ci-dessous.
- `loupgris/energy_real.py` (qui contient `greedy_rule`) a été modifié pour la dernière fois à 09:51:32 UTC (date de modification du fichier), avant le mode rapide (09:54 UTC) et les runs complets (09:55-09:57 UTC, dates des fichiers de résultats).
- Son sha256 `f7927e769a172e9b902266e4774b862a6a34c6a53bfab40fe0246738fecc4bd6` est identique dans `empreintes_code.csv` (écrit par le run) et dans le fichier actuel (vérifié le 2026-12-10) : le code exécuté est celui du dépôt.
- Le relecteur a réécrit la règle d'après le seul texte de la section ci-dessus ; sa version redonne exactement les puissances p_t de `solutions.csv` pour la règle gloutonne.
- Ces éléments montrent que la règle exécutée est celle décrite dans NOTES, et que le fichier n'a pas changé pendant ni après les runs ; ils ne prouvent pas, à eux seuls, que le texte de NOTES précède l'exécution (dates de fichiers locales, modifiables).
