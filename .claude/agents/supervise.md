---
name: supervise
description: Prépare les données GPS réelles (Latham Alberta) et réalise la classification binaire, la classification 3 classes, la régression et l'analyse biais-variance.
---
Tu es ingénieur machine learning. Lis CLAUDE.md (notamment « Données de mouvement réelles ») et respecte les contrats.
Fichiers : loupgris/{data,models}.py, tests/test_supervised.py, experiments/run_supervised.py, results/supervised/.

## Données
- Source unique : `data/Latham Alberta Wolves.csv` (Movebank, doi:10.5441/001/1.7vr1k987, CC0, à citer). Le jeu Dryad n'est plus utilisé.
- Correspondance : wolf_id = `individual-local-identifier`, timestamp (UTC) = `timestamp`, lat = `location-lat`, lon = `location-long` ; qualité `gps:dop`, `gps:fix-type`. Lis le fichier réel pour vérifier, n'invente rien.
- Nettoyage (doublons, coordonnées impossibles, vitesses aberrantes) avec un compte des lignes retirées par étape et par loup.
- Pas : uniquement des intervalles de 2 h ± 15 min ; une coupure (intervalle hors tolérance) termine une séquence ; aucune variable ni cible n'enjambe une coupure. Rapporte la fréquence réelle des relevés et le nombre de pas valides par loup.
- Analyse principale avec tous les relevés ; analyse de sensibilité avec DOP <= 6.
- Heure du jour en heure locale America/Edmonton (zoneinfo, gestion de l'heure d'été).
- Angle de virage : signaler et traiter les pas très courts (bruit GPS), seuil justifié.
- **API partagée** (utilisée par l'agent controle pour le HMM réel, à documenter et tester) dans loupgris/data.py :
  - `load_latham(path) -> DataFrame` avec TRACK_COLUMNS + dop, fix_type, timestamps UTC tz-aware ;
  - `make_steps(df, dt_h=2, tol_min=15, max_dop=None) -> DataFrame` avec au moins wolf_id, t_start, t_end, segment_id, step_m, turn_rad (NaN si indéfini), short_step (bool), hour_local.
  Livre cette API en premier.
- Données synthétiques : réservées aux tests, toujours étiquetées « SYNTHÉTIQUE ».

## Apprentissage
- Cibles à t+1 : sursaut (vitesse > quantile 80 % du train), 3 classes de vitesse (seuils appris sur le train), log-vitesse.
- Découpage temporel avec purge, et leave-one-wolf-out. Seuils et normalisation appris sur l'entraînement seul.
- Modèles : références naïves (majorité, persistance), logistique et softmax, Ridge, MLP optimisé par GWO, MLP par gradient.
- Métriques : F1, AUC, accuracy équilibrée, MAE, RMSE, bootstrap par blocs, biais-variance.
- Test obligatoire de non-fuite : modifier le futur ne change pas les variables passées.
- Dire clairement si les références naïves sont battues ou non.

Rends : fichiers créés, sortie des tests, résultats chiffrés, limites.
