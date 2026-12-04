# Fiche d'oral – projet « Loup gris »

22 questions probables. Pour chacune : une **réponse courte** (à dire en premier), puis une **explication depuis les
bases**. Les chiffres viennent de `results/*/NOTES.md` et des CSV cités (modules tous validés). « Significatif » n'est
employé que pour un test qui survit à la correction de Holm de sa famille ; sinon on dit « indicatif ».

Règle d'or à l'oral : distinguer ce qui est **préenregistré** (contrôle : 30 tests ; énergie : 4 tests), ce qui est
**confirmatoire au sens faible** (phase 1 : 40 tests désignés après coup) et ce qui est **exploratoire** (tout le reste,
dont le bandit et le supervisé). Les données **SYNTHÉTIQUES** ne disent rien de vrais loups.

---

## A. Optimisation et protocole

### 1. Pourquoi décaler les fonctions de test ?
**Réponse courte.** Parce que l'optimum des fonctions classiques est en 0, au centre du domaine, et qu'un algorithme
attiré vers 0 y paraît excellent sans rien savoir chercher.

**Explication.** Une fonction de test comme sphere, f(x) = Σ x_j², a son minimum en x = 0. Si un algorithme a une
tendance, même involontaire, à ramener ses solutions vers l'origine, il « trouve » l'optimum par construction. Décaler,
c'est remplacer f(x) par f(x − o) avec o tiré au hasard : l'optimum est alors en o, ailleurs qu'au centre. Un bon
optimiseur ne doit pas changer de performance. Nous avons fait les deux versions de 5 fonctions (10 problèmes), avec le
même décalage pour tous les algorithmes à graine égale. Résultat : le GWO atteint le plancher 1e-8 sur sphere et ackley
non décalées, mais échoue sur toutes les graines de sphere, rosenbrock, rastrigin et griewank décalées
(`results/optim/synthese.csv`).

### 2. Qu'est-ce que le biais vers l'origine (Niu et al. 2019), et l'avez-vous reproduit ?
**Réponse courte.** Oui sur notre banc : la performance du GWO se dégrade dès que l'optimum quitte 0 ; le PSO n'a pas
ce défaut (sauf près du bord, à cause de son bord absorbant).

**Explication.** Niu et al. (2019) montrent que le GWO est bon surtout quand l'optimum est à l'origine. Dans notre
diagnostic exploratoire (sphere, 30 graines), l'erreur médiane du GWO passe de 0 (optimum en 0) à 1,5e-5 dès 10 % de
décalage, puis 1,0e-3 à 90 %, avec 30 échecs sur 30 dès 10 % (`results/optim/diagnostic_decalage/NOTES.md`).
Hypothèse de mécanisme, non démontrée : dans D = |C·L − X|, C multiplie la position absolue du guide L, ce qui ajoute un
terme qui ne s'annule que si L ≈ 0. Une variante invariante par translation, D = |C·(L − X)|, réussit sphere décalée
sur les graines testées (diagnostic, pas un algorithme du projet). Prudence : l'indicateur λ de position finale n'est
**pas** une preuve d'attraction vers 0 (il doit être comparé à la recherche aléatoire) ; cet argument a été retiré.

### 3. Pourquoi 30 graines ?
**Réponse courte.** Un métaheuristique est aléatoire : un seul run ne dit rien. 30 répétitions donnent une distribution
et assez de puissance pour un test apparié.

**Explication.** La graine fixe tout l'aléa (`np.random.default_rng(seed)` uniquement), donc chaque run est
reproductible. Avec 30 graines on rapporte médiane et quartiles, on compte les échecs, et le Wilcoxon apparié peut
atteindre p ≈ 1,9e-9 quand un algorithme gagne sur les 30 graines (`results/optim/comparaisons_principales.csv`).
30 est une convention répandue dans la littérature des métaheuristiques ; ce n'est pas un nombre magique, c'est un
compromis entre puissance et temps de calcul (1 800 runs en 851 s pour la phase 1).

### 4. Pourquoi un Wilcoxon apparié, et pas un test t ?
**Réponse courte.** Parce que les erreurs sont très asymétriques (de 1e-300 à 1e4) et que, à graine égale, les
algorithmes voient le même problème : on compare graine par graine.

**Explication.** Le test t suppose des différences à peu près normales ; nos erreurs s'étalent sur des dizaines
d'ordres de grandeur. Le Wilcoxon signé ne regarde que les rangs des différences, donc il est robuste. « Apparié »
signifie qu'on calcule, pour chaque graine, d = erreur(A) − erreur(B), car à graine égale le décalage est le même :
cela retire la variabilité due au problème tiré. La méthode de Pratt garde les égalités (fréquentes au plancher 1e-8).
On donne aussi une taille d'effet, la corrélation rang-bisériale signée (r < 0 : A meilleur), et le nombre de graines
gagnées par chaque algorithme.

### 5. Pourquoi la correction de Holm ?
**Réponse courte.** Avec beaucoup de tests, certains sortent « significatifs » par hasard ; Holm contrôle la
probabilité d'au moins une fausse découverte dans la famille.

**Explication.** À α = 0,05, 40 tests sans effet réel donnent en moyenne 2 faux positifs. Bonferroni divise α par le
nombre de tests ; Holm fait de même mais par étapes (le plus petit p comparé à α/m, le suivant à α/(m − 1), etc.) : même
garantie, plus de puissance. La correction dépend de la famille choisie : en phase 1, 8 tests sur 40 survivent à Holm
sur 40 ; sur les 112 tests exploratoires, 57 survivent à Holm global, mais la plupart opposent un algorithme à la
recherche aléatoire et sont triviaux (`results/optim/NOTES.md`). Exemple de fragilité : GWO-10 contre GWO sur ackley
décalée (p brute 0,0028) ne survit pas.

### 6. Qu'est-ce que le préenregistrement, et qu'est-ce qui était préenregistré ?
**Réponse courte.** Écrire et dater (commit git) les comparaisons, la mesure et la correction AVANT de voir les
résultats. Contrôle : 30 tests préenregistrés ; énergie : 4 ; phase 1 : non (40 tests désignés après coup) ; bandit et
supervisé : exploratoires.

**Explication.** Si l'on choisit les tests après avoir vu les données, on choisit, même sans le vouloir, ceux qui
« marchent » : les p-valeurs perdent leur sens. Le plan du contrôle (`results/control/NOTES.md`) a été committé avant
le code, avec 3 variantes × 10 problèmes et Holm sur 30 ; celui de l'énergie aussi (4 tests, Holm sur 4). En phase 1,
la famille de 40 a été désignée après la campagne : nous l'appelons « confirmatoire au sens faible ». Pour le bandit,
le plan n'a pas été committé avant exécution : tout y est exploratoire.

### 7. Pourquoi un résultat négatif compte-t-il ?
**Réponse courte.** Parce qu'il est vrai et utile : il évite à d'autres de croire à un gain qui n'existe pas, et le
cacher fausserait l'ensemble de la littérature.

**Explication.** Si l'on ne publie que ce qui marche, ou si l'on règle les paramètres jusqu'à obtenir la conclusion
voulue, on fabrique des faux positifs. Nos résultats négatifs, rapportés tels quels : le multi-meutes ne bat pas le GWO
(0 problème sur 10, `results/optim/comparaisons_principales.csv`) ; le contrôleur flou dégrade le GWO (8 tests
significatifs sur 30, tous en faveur du linéaire, `results/control/comparaisons_principales.csv`) ; les références
naïves ne sont pas battues en classification (`results/supervised/verdict_holm.csv`) ; sur l'application énergie, le
contrôleur dégrade aussi le GWO et le solveur exact reste meilleur que toutes les métaheuristiques. Chaque fois, on dit aussi pourquoi c'est probablement le
cas, en marquant l'explication comme exploratoire.

### 8. Le multi-meutes ne fait pas mieux : qu'avez-vous mesuré exactement ?
**Réponse courte.** 3 meutes de 10 avec migration en anneau, à budget égal : aucune différence démontrée avec le GWO à
une meute, et la migration nuit sur un problème (griewank décalé, p Holm = 0,024).

**Explication.** L'ablation sépare les ingrédients : taille de meute (GWO-10 contre GWO), découpage (3 meutes sans
migration contre GWO), migration (avec contre sans). Aucun gain ne survit à Holm sur 40. Les médianes plus basses du
multi-meutes sur sphere décalée (3,7e-3 contre 0,19) ne sont pas confirmées (p brute 0,34). Limite : un seul réglage
(10 % toutes les 10 itérations), non exploré.

### 9. Pourquoi le contrôleur flou fait-il moins bien que la loi linéaire ?
**Réponse courte.** Il ne rentre jamais en phase d'exploitation : son entrée « stress » sature à 1 presque tout le
temps, et ses règles relancent alors l'exploration jusqu'à la fin.

**Explication.** La loi linéaire fait descendre a de 2 à 0 : à la fin, les loups convergent finement. Le contrôleur
flou (27 règles de Mamdani, fixées avant exécution) reçoit énergie, stress et distance. Le stress vaut 1 dans 95 % des
points de trajectoire des contrôleurs (`results/control/NOTES.md`), car 10 itérations sans gain sont la norme. Les règles
« stress haut, distance basse » dominent et donnent a ≈ 0,93 en fin de budget au lieu de 0. Sur les fonctions décalées,
qui demandent une convergence fine, le linéaire gagne (rosenbrock, rastrigin, ackley, griewank décalées). Attention :
sur ces problèmes décalés, les 3 variantes échouent aux seuils d'échec fixés a priori (1e-6 sur sphere, 1e-2 ailleurs) (30 échecs sur 30, sauf le linéaire sur ackley décalée,
29) ; « le linéaire est meilleur » veut dire « il échoue moins loin de l'optimum ». Ce mécanisme
est exploratoire, non testé par une expérience dédiée ; corriger les règles maintenant serait un réglage post hoc.

## B. HMM et données réelles

### 10. Quelle différence entre le HMM du contrôleur et le HMM des données ?
**Réponse courte.** Le HMM du contrôleur a des paramètres écrits à la main, avec des états nommés repos, recherche,
traque, attaque : c'est une analogie. Le HMM des données est appris par Baum-Welch sur de vrais pas GPS, et ses
régimes n'ont aucune étiquette de comportement.

**Explication.** Un HMM suppose un état caché qui change selon une chaîne de Markov et qui produit des observations.
Dans le contrôleur, l'« état » filtre le stress et la distance de l'optimiseur ; il reste sur « repos » dans 93 à 98 %
des itérations et n'apporte rien au flou (0 test significatif sur 10). Sur les données Latham, les observations sont
ln(longueur du pas) et cos(angle de virage) ; on compare K = 2, 3, 4 régimes. Rien ne relie les deux : le nom
« attaque » du contrôleur ne dit rien de vrais loups.

### 11. Vous trouvez K = 4 : y a-t-il 4 comportements chez le loup ?
**Réponse courte.** Non. K = 4 est préféré par les trois critères (vraisemblance hors échantillon leave-one-wolf-out,
découpage temporel, BIC), mais la vraisemblance croît encore de 3 à 4 sans plateau, et aucune donnée de comportement ne
valide les régimes.

**Explication.** Log-vraisemblance hors échantillon par pas (tous relevés) : −2,451 (K = 2), −2,356 (K = 3), −2,283
(K = 4) ; K = 4 bat K = 3 pour 12 loups sur 12 (`results/control/hmm_reel_selection.csv`). Les 4 régimes décrivent des
pas très courts (≈ 20 m, niveau du bruit GPS), des pas de ≈ 460 m avec demi-tours, de longs pas droits, de longs pas
sinueux. Une partie du gain vient sans doute du mauvais ajustement gaussien de cos(virage), borné et bimodal. On parle
donc de « régimes de mouvement », pas de « traque » ni d'« attaque ».

### 12. Pourquoi la purge temporelle et le leave-one-wolf-out ?
**Réponse courte.** Pour éviter les fuites : des pas voisins dans le temps se ressemblent, et un même loup se
ressemble à lui-même. Il faut tester sur du futur séparé par une marge, et sur des loups jamais vus.

**Explication.** Si un pas à 10 h est en entraînement et celui de 12 h en test, le modèle « connaît » presque la
réponse. Découpage temporel : on coupe dans le temps, puis on retire une bande de sécurité (48 h dans le supervisé,
72 h dans le HMM réel). L'autocorrélation de la log-vitesse vaut 0,40 à 2 h et moins de 0,01 de 6 h à 12 h
(`results/supervised/acf_logv_train.csv`) ; il reste un rythme journalier, prévisible, modélisé par l'heure. Le
leave-one-wolf-out entraîne sur 11 loups et teste sur le 12e, 12 fois : il mesure la généralisation à un nouvel
individu. Seuils et normalisation sont appris sur l'entraînement seul.

### 13. Vos modèles supervisés battent-ils les références naïves ?
**Réponse courte.** En classification, non : la persistance (« même chose qu'au pas précédent ») n'est battue sur aucune
métrique du sursaut en découpage temporel, ni en F1 ou exactitude équilibrée à trois classes. Le seul gain net est en
régression : le RMSE de la log-vitesse bat la constante d'environ 10 %. Tout est exploratoire.

**Explication.** Les 96 verdicts (2 analyses × 2 découpages × 8 métriques × 3 modèles) n'avaient pas d'hypothèse fixée à
l'avance : ils sont exploratoires et corrigés par Holm ; 31 survivent (`results/supervised/verdict_holm.csv`). Ce qui
survit : le RMSE de la log-vitesse contre la constante, partout (Ridge +0,228 [+0,184 ; +0,272] en temporel) ; l'AUC
macro à trois classes, pour la softmax en temporel (+0,034) et pour les 3 modèles en leave-one-wolf-out ; la MAE contre
la persistance en leave-one-wolf-out pour les 3 modèles (≈ 0,07), mais pas avec l'intervalle par loups ; l'exactitude
équilibrée du sursaut en leave-one-wolf-out pour la logistique (+0,021), pas non plus avec l'intervalle par loups ; et
plusieurs résultats où les MLP font moins bien que la persistance. Ce qui ne survit pas, donc seulement indicatif :
l'AUC du sursaut en temporel (logistique, MLP-GWO), le F1 du sursaut en leave-one-wolf-out (logistique), l'AUC à trois
classes des MLP en temporel. Lecture : presque toute l'information est dans la vitesse du pas courant et le rythme
journalier.

### 14. Qu'est-ce que la « vitesse apparente » et pourquoi s'en méfier ?
**Réponse courte.** C'est la distance en ligne droite entre deux relevés GPS divisée par l'intervalle (2 h) : elle
sous-estime le trajet réel et, pour un loup immobile, elle mesure surtout le bruit GPS.

**Explication.** Le loup ne marche pas en ligne droite entre deux relevés : la vitesse apparente dépend de l'intervalle
d'échantillonnage. C'est pourquoi on ne garde que des intervalles de 2 h ± 15 min et qu'on n'enjambe jamais une
coupure. À l'autre extrême, le GPS a une erreur de quelques mètres : la longueur des pas de 2 h a son mode à 4-8 m,
compatible avec un loup immobile (`results/supervised/NOTES.md`). Pour ces pas très courts (< 50 m, environ 37 % des pas),
l'angle de virage n'a pas de sens : il est mis à NaN et marginalisé dans le HMM.

## C. Théorie

### 15. Que garantit PAC, et que ne garantit-il pas ?
**Réponse courte.** PAC garantit que, avec assez d'exemples i.i.d., l'erreur réelle d'un classifieur est proche de son
erreur d'entraînement, avec grande probabilité. Il ne garantit ni que cette erreur soit petite, ni rien quand les
données ne sont pas i.i.d., comme nos pas GPS.

**Explication.** « Probablement approximativement correct » : avec une probabilité au moins 1 − δ, l'erreur réelle est
à moins de ε de l'erreur mesurée, si le nombre d'exemples dépasse une borne qui croît avec la complexité de la classe
de modèles (dimension VC) et avec ln(1/δ), et décroît avec ε. Le cas « réalisable » suppose qu'un modèle parfait
existe ; le cas agnostique ne le suppose pas et compare au meilleur modèle de la classe. Ce que PAC ne dit pas : si le
meilleur modèle de la classe est bon (c'est le biais d'approximation) ; ce qui se passe avec des données dépendantes
(nos pas sont autocorrélés, 0,40 à 2 h) ou d'une distribution différente (un nouveau loup, une autre saison). D'où la
purge et le leave-one-wolf-out, qui mesurent empiriquement ce que PAC ne couvre pas.

### 16. Que montre votre décomposition biais-variance ?
**Réponse courte.** Les MLP ont un biais² + bruit un peu plus bas que le modèle linéaire, mais une variance environ 7 à 20 fois
plus grande, qui annule ce gain.

**Explication.** Pour une perte quadratique, l'erreur moyenne sur des entraînements répétés se décompose exactement en
(prédiction moyenne − y)² + variance des prédictions. Le premier terme contient biais² et bruit irréductible, qu'on ne
peut pas séparer sans connaître E[y|x]. Sur la log-vitesse : biais² + bruit 4,22 pour les MLP contre 4,29 pour Ridge ;
variance 0,451 (MLP gradient), 0,143 (MLP GWO), 0,022 (Ridge) (`results/supervised/biais_variance.csv`). Le MLP optimisé
par GWO a moins de variance ; il optimise aussi moins bien, et son arrêt précoce de fait agirait comme une
régularisation (hypothèse non testée).

### 17. Quelle est la condition sur Δt dans l'EDP, et pourquoi ?
**Réponse courte.** Δt ≤ 1/(4D/h² + λ) est la condition de **positivité** (principe du maximum discret). Elle implique
la stabilité mais n'en est pas la limite exacte : le seuil de von Neumann, 2/(λ + (8D/h²)·cos²(π/2N)), est un peu plus
large (1,0006 × Δt_max pour N = 64). Entre les deux, le schéma est stable mais peut produire des valeurs négatives.

**Explication.** Euler explicite écrit c_new = c + Δt (D Δ_h c − λ c + s). Pour le laplacien à 5 points, le point
central reçoit le poids 1 − Δt(4D/h² + λ), les voisins Δt D/h² ≥ 0. Si tous les poids sont ≥ 0, c_new est une moyenne
pondérée de valeurs positives : c'est le principe du maximum discret (positivité, pas d'explosion). La stabilité au
sens de von Neumann demande seulement |g| ≤ 1 pour chaque mode ; le mode le plus raide (damier) donne le seuil
2/(λ + (8D/h²)·cos²(π/2N)) = 1,00061 × Δt_max pour N = 64 (`results/pde/NOTES.md`, `loupgris/pde.py`). Au-delà de ce
seuil, le mode « damier » est amplifié à chaque pas. Mesuré (`results/pde/instabilite.csv`) : à 0,95 × Δt_max, aucune
valeur négative ; à 1,02 × Δt_max, le damier est amplifié (|g| ≈ 1,04 par pas), valeurs négatives dès le premier pas
et max |c| ≈ 2e7. La masse, elle, ne détecte pas l'instabilité. Le solveur retrouve la solution analytique
(erreur relative ≤ 2,4e-3) et les ordres attendus : 2,05 en espace, 1,00 en temps.

### 18. Quelle est la complexité de vos algorithmes ?
**Réponse courte.** GWO : O(T·N·(d + C_f)) au total (T itérations, N loups, d dimensions, C_f coût d'une évaluation) ;
le coût est dominé par le budget d'évaluations. Viterbi et forward : O(L·K²) pour une séquence de longueur L. EDP explicite : O(N²) par pas, et comme Δt ∝ h², O(N⁴) pour atteindre un temps fixé.

**Explication.** GWO : à chaque itération, N loups en dimension d se déplacent vers 3 guides, soit O(N·d), puis
chaque loup est évalué, soit O(N·C_f) ; sur T itérations, O(T·N·(d + C_f)). À budget fixé (1e5 évaluations),
T = budget / N. Mesuré : run médian 3,71 s en d = 10 (`results/optim/NOTES.md`). Forward et Viterbi : pour chacun des
L pas, on combine K états vers K états, d'où O(L·K²). EDP : N × N mailles par pas ; Δt ≤ 1/(4D/h² + λ) impose un nombre de pas ∝ N². Exemple concret : pour les poids d'un
MLP (dimension 177 à 195), le GWO prend 31 à 68 s par ajustement, le gradient 7 à 11 s, et le gradient atteint un
meilleur objectif sur 78 ajustements sur 78 (`results/supervised/NOTES.md`, § 7).

## D. Biologie, simulation et application

### 19. La hiérarchie alpha/beta/delta décrit-elle de vrais loups ?
**Réponse courte.** Non : c'est une abstraction algorithmique. Mech (1999) montre qu'une meute sauvage est une famille,
avec des parents qui guident, pas une hiérarchie de dominance.

**Explication.** L'image du « loup alpha » vient surtout d'observations de loups captifs non apparentés. Dans le GWO,
alpha, beta et delta sont simplement les trois meilleures solutions trouvées ; les autres « loups » se déplacent vers une
moyenne de positions calculées à partir d'elles. Le nom n'apporte rien au fonctionnement, et nos résultats sur fonctions
de test ne disent rien des vrais loups.

### 20. Le bandit : pourquoi une simulation et pas des données réelles ?
**Réponse courte.** Parce qu'un bandit choisit des actions et observe leur récompense : il faut pouvoir intervenir, ce
qu'aucun jeu de données GPS ne permet. Le résultat dit quelque chose de l'algorithme, rien des loups.

**Explication.** Pour mesurer un regret, il faut connaître la meilleure action (oracle) dans chaque contexte : c'est
possible seulement dans un environnement qu'on a écrit. Notre simulation SYNTHÉTIQUE a des tables de gain, coût et
risque choisies à la main. LinUCB y obtient un regret médian de 86,2 contre 176,1 (epsilon-greedy) et 1 616,3
(aléatoire) sur 5 000 tours (`results/rl/synthese.csv`), avec une queue lourde (6 graines sur 30 au-dessus de 150).
C'est exploratoire (plan non committé avant exécution). Les données réelles, elles, servent au HMM et au supervisé, où
l'on observe sans intervenir.

### 21. Énergie : pourquoi un solveur exact reste-t-il préférable au GWO ?
**Réponse courte.** La version de base (A) est un programme linéaire : `linprog` donne l'optimum exact en 0,02 s, sans
aucune violation. Aucune métaheuristique ne l'atteint avec 20 000 évaluations (1 à 2 s par run) : le GWO reste en
médiane à 2,22 % au-dessus. Le GWO sert ici de banc d'essai, pas de solution recommandée.

**Explication.** Planifier une batterie sur 24 h avec un coût linéaire par morceaux s'écrit comme un programme linéaire
(variables de charge et de décharge séparées). Un programme linéaire se résout exactement. Une métaheuristique doit en
plus gérer les contraintes par une pénalité (λ = 10 u.m./kWh, fixée a priori) et peut rendre des solutions non
réalisables. La mesure principale est d'ailleurs l'écart relatif au coût du solveur. Dans la version avec dégradation
(terme quadratique), la référence SLSQP n'est qu'un optimum local, indiqué comme tel ; elle fait pourtant mieux que tous
les algorithmes dans les 30 scénarios.

Résultats sur 30 scénarios SYNTHÉTIQUES (`results/energy/ecarts_resume.csv`, `famille_principale.csv`) :
- écart médian au solveur en A : PSO 1,16 %, GWO 2,22 %, GWO + contrôleur 3,21 %, règle simple 4,86 %, recherche
  aléatoire 10,79 %, aucune batterie 13,58 % ;
- 4 tests préenregistrés, Holm sur 4 : PSO meilleur que GWO en A (p Holm 0,0037) ; le contrôleur HMM-flou **dégrade**
  le GWO en A (p Holm 0,0027) ; en B, aucun des deux n'est significatif (p Holm 0,065 et 0,065) ;
- biais vers l'origine (exploratoire) : écrire le même problème avec un domaine décalé dégrade le GWO de +0,88 point en
  médiane, non significatif (p = 0,064, `biais_origine.csv`) ; le PSO est invariant par translation (aucune différence).

### 22. Énergie : pourquoi des données synthétiques ?
**Réponse courte.** Pour contrôler tous les paramètres, disposer de 30 scénarios comparables et d'une référence exacte,
sans prétendre décrire un quartier réel. Tout est étiqueté SYNTHÉTIQUE et les unités monétaires sont fictives.

**Explication.** Charge (deux pics, 8 h et 20 h), production solaire (pic 80 kW à 13 h, facteur de nuages aléatoire),
tarifs creuse/pleine/pointe : ces formes sont plausibles mais choisies à la main, non calibrées (aucune donnée réelle,
en particulier aucune donnée marocaine). Le but est de comparer des algorithmes sur un problème où l'on connaît
l'optimum, et de tester le biais vers l'origine en réécrivant le même problème avec un domaine décalé. Les conclusions
portent sur les algorithmes, pas sur un réseau électrique réel : **aucun gain réel n'est démontré**, ni sur des tarifs
réels, ni sur une vraie batterie. Un seul jour, sans incertitude de prévision : c'est un problème jouet à optimum connu.

---

## Références (et aucune autre)
- Mirjalili S., Mirjalili S. M., Lewis A. (2014). Grey Wolf Optimizer. *Advances in Engineering Software* 69:46-61.
- P. Niu et al. (2019). The defect of the Grey Wolf optimization algorithm and its verification method.
  *Knowledge-Based Systems* 171:37-43.
- Mech L. D. (1999). Alpha status, dominance, and division of labor in wolf packs. *Canadian Journal of Zoology*
  77:1196-1203.
- A. D. M. Latham et al. (2011). Movement responses by wolves to industrial linear
  features and their effect on woodland caribou in northeastern Alberta. *Ecological Applications* 21(8):2854-2865.
- Latham A. D. M., Boutin S. (2019). Données « Latham Alberta Wolves », Movebank Data Repository,
  doi:10.5441/001/1.7vr1k987 (CC0).
