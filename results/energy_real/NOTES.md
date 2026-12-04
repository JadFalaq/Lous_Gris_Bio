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
