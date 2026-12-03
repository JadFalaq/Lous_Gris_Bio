# PROGRESS – projet Loup gris

Mission finale démarrée le 2026-12-03 à 23 h 32 (heure de la machine). Remise : 2026-12-04.
Budget de calcul restant : environ 70 min (60 + 10 pour l'énergie).

## Fait
- Phase 0 (cca8663), phase 1 (91f06b6, 4603225) : validées par relecteur.
- Phase 2, module RL et EDP : validé par relecteur, committé (c4d649c). 5 réserves faibles restantes.
- Phase 2, module contrôle : relu (VALIDÉ avec réserves), corrections faites et vérifiées par le team lead (80 tests, 31 CSV inchangés, plan intact) ; contre-relecture interrompue par la limite d'usage.
- Phase 2, module supervisé : livré (28 tests), relecture interrompue par la limite d'usage.

## En cours
- Contre-relecture contrôle ; relecture supervisé.
- Application énergie : plan committé avant exécution (results/energy/NOTES.md), agent energie lancé.
- Rapport LaTeX (report/) : rédaction à partir de la phase 1 validée.

## Abandonné
(rien pour l'instant)

## Décisions
- 2026-12-03 23 h 35 – Énergie : « GWO » = gwo_optimize 30 loups ; « GWO + contrôleur » = gwo_optimize + HMMFuzzyController (une meute, seule la sortie a compte). Pénalité λ = 10 u.m./kWh fixée a priori. Paramètres du problème fixés dans le plan.
- 2026-12-03 23 h 35 – Agents energie et rédaction lancés via l'agent générique avec la définition complète dans le prompt (les définitions ajoutées en cours de session ne sont pas rechargées).
- Chaîne LaTeX : pdflatex, xelatex disponibles (pas de latexmk) ; python-pptx absent (repli slides : Beamer seulement).
