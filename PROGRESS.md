# PROGRESS – projet Loup gris

Mission finale démarrée le 2026-12-03 à 23 h 32 (heure de la machine). Remise : 2026-12-04.
Budget de calcul restant : environ 70 min (60 + 10 pour l'énergie).

## Fait
- Phase 0 (cca8663), phase 1 (91f06b6, 4603225) : validées par relecteur.
- Phase 2, module RL et EDP : validé par relecteur, committé (c4d649c). 5 réserves faibles restantes.
- Phase 2, module contrôle : VALIDÉ après contre-relecture (80 tests, 39/40 mutants détectés, le 40e équivalent), committé (b47c374). Réserve cosmétique restante : NOTES.md:131 « jamais » → « en médiane ».
- Phase 2, module supervisé : livré (28 tests), relecture interrompue par la limite d'usage.

- 00 h 2x : phase 2 complète. Supervisé VALIDÉ après contre-relecture, committé (72608ed) ; énergie VALIDÉE, committée (46d50ff). Suite complète : 282 tests verts. data.py committé = version utilisée par le HMM réel (6ea37ede…) : contrôle non affecté (tests contrôle verts).
- Réserves faibles laissées ouvertes (DROP, priorité aux livrables) : rl (5 : formulations, 3 trous de test), contrôle (1 : « jamais »), supervisé (2 : budget GWO branche régression non testé, durée --quick périmée), énergie (6 : contrôleur non testé, « 2 à 4 points », contrôle trust-constr hors script, échelle symlog, Holm exploratoire, tests SLSQP peu sensibles).

## En cours
- Contre-relecture contrôle ; relecture supervisé.
- Application énergie : plan committé avant exécution (results/energy/NOTES.md), agent energie lancé.
- Rapport LaTeX (report/) : rédaction à partir de la phase 1 validée.

- Supervisé : relecture À CORRIGER (11 mutants survivants sur 41, tests multiples non traités dans NOTES) ; corrections en cours (tests + NOTES, data.py inchangé, CSV inchangés).
- Énergie : livré à 23 h 43 (15 tests, mode complet 144 s, protocole non réduit, versions A et B). Famille principale : PSO meilleur que GWO en A, contrôleur pire que GWO en A, rien de significatif en B. Relecture en cours.
- Rapport : premier jet complet, 24 pages, compile sans erreur (23 h 44) ; sections contrôle/supervisé marquées « À CONFIRMER », énergie « RÉSULTATS À VENIR ». Sera mis à jour puis audité.
- Livrables (00 h 00 env.) : run_all.sh (mode rapide de bout en bout en 466 s), README, ligne_sheet.{tsv,md}, FICHE_ORAL (22 questions), slides Beamer 16 pages. L'unique échec pytest de ce passage (test_holm_a_la_main) venait d'une correction de supervise en cours ; suite complète relancée ensuite : 282 passed. Sorties quick/ committées réécrites par ce passage : restaurées par git checkout.
- À corriger dans le rapport : initiales P. Niu (Niu et al. 2019) et A. D. M. Latham (Latham et al. 2011).
- Agent livrables lancé : run_all.sh, README.md, livrables/{ligne_sheet, FICHE_ORAL, slides}.

## Abandonné
- Relance complète de toutes les campagnes en phase 3 : abandonnée faute de budget (optim ~15 min, contrôle ~25 min, supervisé ~42 min, soit plus que les 60 min disponibles). La phase 3 vérifie : tous les tests, tous les scripts en --quick depuis un environnement propre, et les relances bon marché (rl, pde, --reanalyse). Les résultats complets sont ceux des campagnes validées par les relecteurs (reproductibilité déjà contrôlée run par run). run_all.sh --full permet de tout relancer.

## Décisions
- 2026-12-03 23 h 35 – Énergie : « GWO » = gwo_optimize 30 loups ; « GWO + contrôleur » = gwo_optimize + HMMFuzzyController (une meute, seule la sortie a compte). Pénalité λ = 10 u.m./kWh fixée a priori. Paramètres du problème fixés dans le plan.
- 2026-12-03 23 h 35 – Agents energie et rédaction lancés via l'agent générique avec la définition complète dans le prompt (les définitions ajoutées en cours de session ne sont pas rechargées).
- Chaîne LaTeX : pdflatex, xelatex disponibles (pas de latexmk) ; python-pptx absent (repli slides : Beamer seulement).
