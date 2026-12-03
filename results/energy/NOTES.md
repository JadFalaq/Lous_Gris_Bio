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
