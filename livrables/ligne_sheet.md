# Ligne du Google Sheet – projet « Loup gris »

Texte des 16 cases, dans l'ordre des colonnes du Sheet. Version à coller : `ligne_sheet.tsv` (une ligne d'en-têtes, une ligne de contenu, séparées par des tabulations).

Chaque case décrit ce qui a réellement été fait et mesuré. Sources : `results/*/NOTES.md` et CSV. Tous les modules sont validés ; « significatif » n'est employé que pour un test qui survit à la correction de Holm de sa famille.

## 1. Nature

Le loup gris (Canis lupus) sert de source d'inspiration : chasse en meute (optimiseur GWO, multi-meutes), mouvement (HMM, modèles supervisés) et marquage olfactif (EDP). Les volets algorithmiques sont des analogies testées sur des données SYNTHÉTIQUES ; seul le volet mouvement utilise de vrais loups (12 loups GPS d'Alberta, Movebank, CC0).

## 2. Biologique

HMM gaussien de « régimes de mouvement » (log-longueur du pas, cos du virage) sur 8 106 pas de 2 h de 12 loups d'Alberta (Latham & Boutin 2019) : K = 4 préféré à K = 2 et 3 par vraisemblance leave-one-wolf-out, découpage temporel purgé et BIC, sans étiquette de comportement (pas de « traque » ni d'« attaque »). La hiérarchie alpha/beta/delta du GWO reste une abstraction algorithmique (Mech 1999 : une meute sauvage est une famille).

## 3. I.C swarm & Multi

GWO (30 loups) et multi-meutes 3 × 10 avec migration comparés au PSO et à la recherche aléatoire, même budget (1e5 évaluations), 30 graines, 5 fonctions décalées et non décalées. Multi-meutes sans gain démontré sur le GWO (0 problème sur 10 après Holm) ; la migration nuit même sur griewank décalé (p Holm = 0,024). Sur l'application énergie SYNTHÉTIQUE (batterie de quartier, 30 scénarios), le PSO bat aussi le GWO en version linéaire (écart médian au solveur exact 1,16 % contre 2,22 %, p Holm(4) = 0,0037).

## 4. Paramètres

Paramètres de la littérature, non réglés : GWO a linéaire 2 → 0 ; PSO à constriction (χ = 0,72984, c1 = c2 = 2,05) ; multi-meutes 10 % de migration toutes les 10 itérations. Ablation de la taille de meute (10 contre 30 loups, budget égal) : aucune différence après Holm sur 40 tests.

## 5. Explo & Exploit

Le GWO réussit quand l'optimum est en 0 mais échoue sur toutes les graines de 4 fonctions décalées sur 5 (26/30 sur ackley) : PSO meilleur sur fonctions décalées (4 sur 5) et sur rosenbrock non décalé, GWO meilleur sur rastrigin et griewank non décalés. Biais vers l'origine (Niu et al. 2019) reproduit : dans un diagnostic exploratoire sur sphere, le GWO échoue sur 30/30 graines dès 10 % de décalage ; sur l'application énergie, décaler le domaine dégrade le GWO de +0,88 point en médiane, sans significativité (p = 0,064, exploratoire).

## 6. Contrôle des paramètres

Contrôleur flou de Mamdani (27 règles) et HMM a priori + flou pilotant a et le taux de migration, 30 comparaisons préenregistrées (Holm sur 30) : 8 significatives, toutes en faveur du GWO linéaire sur 4 fonctions décalées où les 3 variantes échouent aux seuils d'échec fixés a priori (1e-6 sur sphere, 1e-2 ailleurs) (« meilleur » = « échoue moins loin »), et 0 sur 10 entre flou et HMM + flou. Explication exploratoire : le stress sature (= 1 dans 95 % des points) et le contrôleur n'exploite jamais finement ; sur l'application énergie SYNTHÉTIQUE, il dégrade aussi le GWO en version linéaire (p Holm(4) = 0,0027).

## 7. Classification

Prédiction d'un « sursaut » de vitesse au pas suivant (12 loups réels, découpage temporel purgé 48 h et leave-one-wolf-out) : logistique et MLP (poids par GWO ou par gradient) ne battent la référence naïve « persistance » sur aucune métrique en découpage temporel. Seul gain qui survit à Holm (96 verdicts exploratoires, 31 survivants) : exactitude équilibrée de la logistique en leave-one-wolf-out, +0,021, mais pas avec l'intervalle par loups.

## 8. Multiclass

Trois classes de vitesse (tertiles appris sur l'entraînement) : softmax et MLP ne battent pas la persistance en F1 macro ni en exactitude équilibrée, quel que soit le découpage, et les MLP font significativement moins bien sur plusieurs de ces métriques (Holm). Seule l'AUC macro est meilleure après Holm : softmax en temporel (+0,034 [+0,020 ; +0,049]) et les 3 modèles en leave-one-wolf-out (+0,028 à +0,042) ; meilleur classement en probabilité, pas meilleure classe prédite. Exploratoire.

## 9. RL

Bandit contextuel sur simulation SYNTHÉTIQUE (5 actions de chasse, T = 5 000, 30 graines) : LinUCB a un regret médian de 86,2 contre 176,1 pour epsilon-greedy et 1 616,3 pour l'aléatoire (oracle = 0). Queue lourde (6 graines sur 30 au-dessus de 150) ; non préenregistré, exploratoire, et sans rapport avec le comportement de vrais loups.

## 10. Regression

Log-vitesse du pas suivant : Ridge et MLP battent la constante en RMSE d'environ 10 % dans tous les cas (Ridge +0,228 [+0,184 ; +0,272] en temporel), seul gain net, qui survit à Holm. En MAE, la persistance n'est pas battue en temporel ; en leave-one-wolf-out les 3 modèles la battent d'environ 0,07 (survit à Holm), mais pas avec l'intervalle par loups. Exploratoire.

## 11. Learning Theory

Partie théorique du rapport : PAC, PAC agnostique, dimension VC et hypothèse i.i.d., sans mesure propre. Les pas GPS violent l'i.i.d. (autocorrélation de la log-vitesse 0,40 à 2 h, composante journalière), d'où la purge temporelle et le leave-one-wolf-out ; les bornes PAC ne s'y appliquent pas telles quelles.

## 12. Statistical test

Wilcoxon apparié (Pratt), taille d'effet rang-bisériale signée, Holm par famille : phase 1, 40 tests désignés après coup (confirmatoire faible, 8 significatifs) ; contrôle, 30 préenregistrés (8 significatifs) ; énergie, 4 préenregistrés (2 significatifs, version B non significative, p Holm 0,065). Friedman, bandit et supervisé (bootstrap par blocs apparié, 96 verdicts, Holm : 31 survivent) sont exploratoires.

## 13. Bias & Variance

Décomposition exacte biais² + bruit / variance sur 30 rééchantillons bootstrap par blocs (données réelles) : les MLP ont un biais² + bruit un peu plus bas que Ridge (4,22 contre 4,29 sur la log-vitesse) mais une variance environ 7 à 20 fois plus grande. Le MLP optimisé par GWO a moins de variance que par gradient (régularisation par arrêt précoce : hypothèse non testée) ; biais et bruit ne sont pas séparables.

## 14. Convergence

Courbes de convergence sur 30 graines : GWO au plancher 1e-8 sur sphere et ackley non décalés (et sur 29 graines sur 30 pour rastrigin non décalé), stagnation loin de l'optimum sur les fonctions décalées. Pour les poids du MLP, le GWO finit au-dessus du gradient sur 78 ajustements sur 78 ; EDP : ordres de convergence mesurés 2,05 en espace et 1,00 en temps.

## 15. Complexité

GWO : O(T·N·(d + C_f)) au total (T itérations, N loups, d dimensions, C_f coût d'une évaluation), dominé par le budget d'évaluations (1e5, run médian 3,71 s en d = 10) ; Viterbi et forward en O(L·K²) ; EDP explicite : O(N²) par pas et Δt ∝ h², donc O(N⁴) jusqu'à un temps fixé. Mesuré : un MLP optimisé par GWO prend 31 à 68 s contre 7 à 11 s par gradient (découpage temporel) ; pour la batterie, linprog résout le programme linéaire en 0,02 s contre 1 à 2 s par run de métaheuristique.

## 16. EDP

Réaction-diffusion du marquage ∂c/∂t = DΔc − λc + s, Euler explicite, bord à flux nul : solution analytique retrouvée (erreur relative ≤ 2,4e-3), ordres 2,05 en espace et 1,00 en temps. Δt ≤ 1/(4D/h² + λ) est la condition de positivité ; la limite de stabilité de von Neumann est un peu plus large (1,0006 ×). À 1,02 × : instabilité et valeurs négatives dès le premier pas ; le territoire marqué est une illustration SYNTHÉTIQUE.

## Sources des chiffres

| Chiffre | Fichier |
|---|---|
| 8 106 pas, K = 4 préféré (LOWO, temporel, BIC) | `results/control/NOTES.md`, `results/control/hmm_reel_selection.csv` |
| 0/10 multi-meutes vs GWO ; migration p Holm = 0,024 (griewank décalé) ; 8/40 significatifs | `results/optim/comparaisons_principales.csv`, `results/optim/NOTES.md` |
| PSO vs GWO par problème ; échecs GWO décalé (26 à 30/30) | `results/optim/comparaisons_principales.csv`, `results/optim/synthese.csv` |
| 30/30 échecs GWO dès 10 % de décalage | `results/optim/diagnostic_decalage/NOTES.md` |
| 8/30 significatifs, tous pour le linéaire ; 0/10 flou vs HMM + flou ; stress = 1 dans 95 % | `results/control/comparaisons_principales.csv`, `results/control/NOTES.md` |
| +0,034 [+0,020 ; +0,049] ; +0,028 à +0,042 ; Ridge RMSE +0,228 [+0,184 ; +0,272] ; BA +0,021 ; MAE ~0,07 en LOWO | `results/supervised/verdict_references_naives.csv` |
| 96 verdicts exploratoires, 31 survivent à Holm ; survivants et non-survivants | `results/supervised/verdict_holm.csv`, `results/supervised/NOTES.md` § 4 |
| Énergie : p Holm(4) 0,0037 (PSO vs GWO, A), 0,0027 (contrôleur vs GWO, A), 0,065 et 0,065 (B) | `results/energy/famille_principale.csv` |
| Énergie : écarts médians A 2,22 % (GWO), 1,16 % (PSO) | `results/energy/ecarts_resume.csv` |
| Énergie : biais +0,88 point, p = 0,064 | `results/energy/biais_origine.csv` |
| Énergie : linprog 0,02 s ; runs 0,9 à 1,7 s | `results/energy/durees.csv` |
| 4,22 contre 4,29 ; variance environ 7 à 20 fois (6,6 et 20,7 sur la log-vitesse) | `results/supervised/biais_variance.csv` |
| 78/78 ajustements ; 31-68 s contre 7-11 s | `results/supervised/ajustements.csv`, `results/supervised/NOTES.md` § 7 |
| autocorrélation 0,40 à 2 h | `results/supervised/acf_logv_train.csv` |
| regrets 86,2 / 176,1 / 1 616,3 ; 6/30 > 150 | `results/rl/synthese.csv`, `results/rl/NOTES.md` |
| run médian 3,71 s | `results/optim/NOTES.md` (durées, depuis `runs_par_graine.csv`) |
| ordres 2,05 et 1,00 ; erreur relative ≤ 2,4e-3 ; von Neumann 1,0006 × ; instabilité à 1,02 × | `results/pde/convergence.csv`, `results/pde/erreurs_analytiques.csv`, `results/pde/instabilite.csv` |
