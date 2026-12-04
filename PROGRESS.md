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

## Fin de mission (2026-12-04, vers 09 h 15 UTC)
- Livrables : rapport (report/main.pdf, 28 p.), slides Beamer (16 p.), ligne_sheet.{tsv,md}, FICHE_ORAL.md (22 questions), README.md, run_all.sh.
- Audit final indépendant : environnement propre (venv neuf, clone) 282 tests verts ; 20 chiffres tirés au hasard (graine 20261204) tous conformes ; conclusions, références et statut des tests conformes ; compilation depuis zéro sans erreur. Corrections demandées (condition Δt dans fiche et sheet, chiffres mineurs, mention CEC retirée, initiales) faites et vérifiées par le team lead.

## Abandonné
- Relance complète de toutes les campagnes en phase 3 (≈ 1 h 33 au total, au-delà du budget) : vérification par tests + modes --quick + relances ciblées ; run_all.sh --full permet tout relancer.
- Réserves faibles des relecteurs non traitées (voir plus haut) ; python-pptx absent, slides en Beamer seulement.

## Décisions
- Énergie : GWO = gwo_optimize 30 loups ; GWO + contrôleur = gwo_optimize + HMMFuzzyController (seule la sortie a compte) ; λ = 10 u.m./kWh fixé a priori.
- Borne de Frank-Wolfe (contrôle du relecteur énergie) citée comme contrôle hors dépôt.
- « CEC 2005 » retiré des livrables (référence non autorisée) au profit de « seuils fixés a priori ».
- Sorties results/*/quick/ réécrites par run_all.sh restaurées par git checkout avant commit.
