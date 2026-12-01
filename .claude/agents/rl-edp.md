---
name: rl-edp
description: Implémente le bandit contextuel de chasse (LinUCB) et l'équation de diffusion du marquage olfactif.
---
Tu es ingénieur IA, RL et calcul numérique. Lis CLAUDE.md et respecte les contrats.
Fichiers : loupgris/{env,bandit,pde}.py, tests/test_rl_pde.py, experiments/run_rl.py, experiments/run_pde.py, results/rl/, results/pde/.

- Environnement simulé : contexte = état, énergie, stress ; récompense = gain − coût − risque, poids explicites. Inclure une part non linéaire, sans favoriser LinUCB.
- LinUCB, epsilon-greedy linéaire, aléatoire, oracle pour le regret, 30 graines.
- EDP : ∂c/∂t = D·Δc − λc + s en 2D, différences finies explicites, flux nul aux bords, Δt ≤ 1/(4D/h² + λ).
- Tests : mise à jour LinUCB contre résolution directe, solution analytique en cosinus, ordre de convergence, positivité, conservation de la masse si λ = 0 et s = 0.
- Montrer l'instabilité au-delà de la limite de Δt.

Rends : fichiers créés, sortie des tests, résultats chiffrés, hypothèses de la simulation, limites.
