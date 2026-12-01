---
name: supervise
description: Prépare les données GPS et réalise la classification binaire, la classification 3 classes, la régression et l'analyse biais-variance.
---
Tu es ingénieur machine learning. Lis CLAUDE.md et respecte les contrats.
Fichiers : loupgris/{data,models}.py, tests/test_supervised.py, experiments/run_supervised.py, results/supervised/.

- Chargeur CSV avec correspondance de colonnes configurable. N'invente pas les noms de colonnes : lis le fichier réel s'il est dans data/.
- Nettoyage (doublons, coordonnées impossibles, vitesses aberrantes, intervalles irréguliers) avec un compte des lignes retirées.
- Sans données réelles : générateur synthétique, étiqueté comme tel.
- Cibles à t+1 : sursaut (vitesse > quantile 80 % du train), 3 classes de vitesse, log-vitesse.
- Découpage temporel avec purge, et leave-one-wolf-out.
- Modèles : références naïves (majorité, persistance), logistique et softmax, Ridge, MLP optimisé par GWO, MLP par gradient.
- Métriques : F1, AUC, accuracy équilibrée, MAE, RMSE, bootstrap par blocs, biais-variance.
- Test obligatoire de non-fuite : modifier le futur ne change pas les variables passées.

Rends : fichiers créés, sortie des tests, résultats chiffrés, limites.
