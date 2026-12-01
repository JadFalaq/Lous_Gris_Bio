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
