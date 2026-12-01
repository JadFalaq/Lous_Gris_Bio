# Plan de réalisation

## Mise en route
1. Décompresser le kit dans un dossier vide, l'ouvrir dans VS Code.
2. Créer un environnement Python et installer : numpy scipy pandas scikit-learn matplotlib pytest.
3. `git init`, puis ouvrir Claude Code. S'il ne voit pas les agents, relancer la session.
4. Coller le prompt de la phase 0. Ne passer à la phase suivante qu'après vérification, et faire un commit à chaque phase.

## Phase 0 – Socle
> Lis CLAUDE.md et PLAN.md. Tu es le team lead. Délègue à l'agent optim la création de la structure et de loupgris/common.py. Rien d'autre. Puis montre-moi les contrats.

Accepté si : l'import fonctionne et les contrats correspondent à CLAUDE.md.

## Phase 1 – Optimisation (les autres modules en dépendent)
> Délègue la phase 1 à optim, puis fais relire par relecteur. Résume les résultats et les problèmes, puis attends.

Accepté si : tests verts, 30 graines, décalé et non décalé, tests statistiques, courbes de convergence, ablation du multi-meutes.
Colonnes : I.C swarm & Multi, Explo & Exploit, Statistical test, Convergence.

## Phase 2 – Trois modules en parallèle
> Lance en parallèle les agents controle, supervise et rl-edp. Chacun reste dans ses fichiers. Fais ensuite relire chaque module par relecteur.

| Agent | Accepté si | Colonnes |
|---|---|---|
| controle | HMM : test contre l'énumération brute sur un petit cas ET, sur données réelles (Latham), K = 2, 3, 4 comparés par vraisemblance hors échantillon et BIC ; ablation du contrôleur sur 30 graines, famille principale fixée avant exécution (`results/control/NOTES.md`) | Contrôle des paramètres |
| supervise | test de non-fuite, références naïves battues ou non, dit clairement | Classification, Multiclass, Regression, Bias & Variance |
| rl-edp | regret comparé à l'aléatoire et à l'oracle, solution analytique retrouvée | RL, EDP |

## Phase 3 – Intégration
> Fais vérifier par relecteur le projet entier depuis un environnement propre : tous les tests, tous les scripts en --quick puis complets. Fais corriger par l'agent propriétaire de chaque fichier.

## Phase 4 – Rapport
> Rédige le plan du rapport à partir des NOTES.md et des CSV. Ajoute Learning Theory (PAC, PAC agnostique, dimension VC, limite i.i.d.) et Complexité. Chaque chiffre doit renvoyer à un fichier de results/.

Ensuite : mettre à jour la ligne du Google Sheet pour qu'elle décrive ce qui a vraiment été fait.

## Données réelles (avant la phase 2)
Placer dans data/ le jeu Latham Alberta Wolves (Movebank, doi:10.5441/001/1.7vr1k987, CC0, à citer) : `data/Latham Alberta Wolves.csv`. Vérifier la fréquence des relevés. Règles d'usage : voir CLAUDE.md, section « Données de mouvement réelles ».
Le jeu d'Europe centrale (Dryad, doi:10.5061/dryad.cz8w9gjbt) n'est plus utilisé : positions arrondies au degré.
