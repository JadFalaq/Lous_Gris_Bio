# Projet « Loup gris » (Grey Wolf Optimizer) – cours Bio Algo

## Rôle de la session principale : team lead
- Tu coordonnes, tu ne codes pas toi-même. Tout code est confié à un sous-agent de `.claude/agents/`.
- Avant de déléguer : donne au sous-agent l'objectif, ses fichiers, les critères d'acceptation (PLAN.md) et le contexte utile. Il ne voit pas la conversation.
- Après chaque retour : vérifie les preuves (sortie des tests, fichiers de résultats), puis fais passer le sous-agent `relecteur`.
- Arrête-toi à la fin de chaque phase, résume en français et attends mon accord.
- N'annonce jamais un résultat qui n'a pas été exécuté.

## Pile technique
Python 3.11+, numpy, scipy, pandas, scikit-learn, matplotlib, pytest. Toute autre dépendance demande mon accord.

## Contrats partagés (à créer en phase 0 dans `loupgris/common.py`)
- STATES = repos, recherche, traque, attaque
- ACTIONS = chercher, approcher, encercler, attaquer, se_reposer
- TRACK_COLUMNS = wolf_id, timestamp (UTC), lat, lon
- OptResult : best_x, best_f, history (meilleur score après chaque évaluation), n_evals
- Optimiseur (minimisation) : signature `(f, dim, lb, ub, budget, seed, **kw) -> OptResult`, budget d'évaluations respecté exactement
  - Noms imposés : `gwo_optimize`, `multipack_optimize`, `pso_optimize`, `random_search` (pas de nom générique `optimize`), tous avec cette signature.
- Contrôleur : `reset()` puis `step(energy, stress, distance) -> (a dans [0,2], taux_migration dans [0,1])`
  - energy = fraction de budget restante
  - stress = min(1, itérations sans gain / 10). Gain = amélioration du meilleur score > 1e-8 * max(1, |meilleur|).
  - distance = moyenne des distances de chaque loup à l'alpha de sa meute, divisée par sa valeur à la première itération, bornée à [0,1]. (La division par la diagonale du domaine a été écartée : elle reste souvent très petite.)
- Tests des contrats par le comportement (n_evals == budget, history décroissante au sens large, sorties dans les bornes), jamais par `isinstance` (les Protocol `runtime_checkable` ne vérifient pas les signatures).

## Règles scientifiques
- Même budget pour tous les algorithmes comparés, 30 graines, `np.random.default_rng(seed)` uniquement.
- Fonctions de test décalées ET non décalées (biais connu du GWO vers l'origine, Niu et al. 2019).
- Pas de fuite temporelle : variables à t sans information après t ; seuils et normalisation appris sur l'entraînement seul.
- Un résultat négatif se rapporte tel quel. On ne règle pas les paramètres jusqu'à obtenir la conclusion voulue.
- Données synthétiques étiquetées « SYNTHÉTIQUE » partout. Elles ne prouvent rien sur de vrais loups.
- Biologie : la hiérarchie alpha/beta/delta est une abstraction algorithmique (Mech 1999 : une meute sauvage est une famille).

## Données Dryad réelles (`data/`, doi:10.5061/dryad.cz8w9gjbt)
- Positions arrondies au degré (espèce protégée) : aucune variable de mouvement (vitesse, pas, angle) à en tirer.
- Usage autorisé : rythme des relevés, altitude, DOP.
- Mouvement : trajectoires étiquetées « SYNTHÉTIQUE », au rythme d'échantillonnage calé sur le réel.
- Format : dates en jour.mois.année (le README dit l'inverse), heures sans secondes, séparateur `;`, fins de ligne Windows, BOM dans `Trap_day.csv`.
- Nettoyage : écarter les relevés antérieurs à la pose du collier et ceux avec DOP > 6.
- Vérifier la date de pose des 19 colliers (`Trap_day.csv` n'a que 16 lignes, 29456 en double).

## Organisation
`loupgris/` (code), `tests/`, `experiments/run_<module>.py` (option `--quick`), `results/<module>/` (CSV, PNG, NOTES.md en français), `data/`.
Chaque sous-agent n'écrit que dans ses fichiers.
