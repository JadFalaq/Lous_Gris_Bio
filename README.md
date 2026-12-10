# Projet « Loup gris » – bio-algorithmique, du Grey Wolf Optimizer aux vrais loups

Projet de cours de bio-algorithmique. Le loup gris sert de fil conducteur pour construire, tester et **critiquer**
plusieurs familles d'outils : une métaheuristique inspirée de la meute (Grey Wolf Optimizer), le contrôle de ses
paramètres par logique floue et HMM, l'apprentissage statistique sur de vraies trajectoires GPS de loups, un bandit
contextuel, une équation aux dérivées partielles, et une application « smart city » de planification énergétique.

- 📄 **Rapport** : [`rapport_loup_gris.pdf`](rapport_loup_gris.pdf)
- 🎞️ **Présentation** : [`presentation_bio_jadfalaq.pdf`](presentation_bio_jadfalaq.pdf)
- 📊 **Résultats détaillés** : `results/<module>/NOTES.md` (protocole, chiffres, limites) et les CSV dont viennent tous les chiffres

> Ce projet privilégie la rigueur au résultat : même budget pour tous les algorithmes, 30 graines, plans d'analyse
> committés **avant** exécution quand c'était possible, corrections pour tests multiples, relecture indépendante de
> chaque module. La plupart des résultats principaux sont **négatifs**, et ils sont rapportés tels quels.

---

## Le projet en bref

| Module | Question | Méthode | Données | Résultat principal |
|---|---|---|---|---|
| **Optimisation** (`results/optim/`) | Le GWO est-il un bon optimiseur ? | GWO (Mirjalili et al. 2014), GWO multi-meutes avec migration, PSO à constriction, recherche aléatoire ; 5 fonctions de test décalées et non décalées, D = 10, 30 graines, budget 100 000 | fonctions de test (synthétique) | Le GWO réussit quand l'optimum est à l'origine et **échoue sur toutes les graines** dès qu'on le décale (4 fonctions sur 5 ; 26/30 sur ackley) : biais vers l'origine, cohérent avec Niu et al. 2019. Le **PSO est meilleur** sur fonctions décalées. Multi-meutes et migration : **aucun gain démontré**. |
| **Contrôle des paramètres** (`results/control/`) | Un contrôleur flou (et HMM + flou) améliore-t-il le GWO ? | Flou de Mamdani à 27 règles ; HMM à paramètres fixés a priori (analogie, non appris sur des loups) ; ablation sur 10 problèmes, 30 graines ; 30 tests préenregistrés | fonctions de test (synthétique) | 8 tests significatifs sur 30, **tous en faveur du GWO linéaire** : les contrôleurs dégradent l'optimiseur ; le filtre HMM n'apporte rien au flou. |
| **HMM sur trajectoires réelles** (`results/control/`) | Quelle structure dans les déplacements des loups ? | HMM gaussien (numpy) sur log-longueur de pas et angle de virage, K = 1 à 4, vraisemblance hors échantillon (leave-one-wolf-out, découpage temporel purgé) et BIC | **12 loups d'Alberta** (Movebank, CC0), 8 106 pas de 2 h | K = 4 « régimes de mouvement » préféré par tous les critères ; **aucune étiquette comportementale** (pas de « traque » ni d'« attaque ») ; pas de « vrai » K. |
| **Apprentissage supervisé** (`results/supervised/`) | Peut-on prédire le pas suivant d'un loup ? | Classification binaire (sursaut), 3 classes, régression de la log-vitesse ; références naïves, logistique, Ridge, MLP par gradient et MLP optimisé par GWO ; test de non-fuite, purge, leave-one-wolf-out, bootstrap par blocs, biais-variance | 12 loups d'Alberta | Les **références naïves ne sont pas battues** en classification (sauf l'AUC à 3 classes) ; en régression, gain d'environ 10 % de RMSE contre la constante. 96 verdicts exploratoires, 31 survivent à Holm. |
| **Bandit contextuel** (`results/rl/`) | Un agent apprend-il quand chasser ? | LinUCB, epsilon-greedy, aléatoire, oracle ; 30 graines | simulation (synthétique) | Regret médian LinUCB 86,2 contre 176,1 (epsilon-greedy) et 1 616,3 (aléatoire). Plan non préenregistré : **exploratoire**. |
| **EDP** (`results/pde/`) | Simuler la diffusion du marquage olfactif | ∂c/∂t = D·Δc − λc + s, différences finies explicites, flux nul aux bords | vérification numérique | Solution analytique retrouvée ; ordres de convergence 2,05 (espace) et 1,00 (temps) ; Δt ≤ 1/(4D/h² + λ) est la condition de **positivité** (la stabilité de von Neumann est un peu plus large, 1,0006 ×). |
| **Énergie, étude préliminaire** (`results/energy/`) | Le GWO peut-il planifier une batterie de quartier ? | Batterie sur 24 h, versions linéaire (A, référence linprog) et avec dégradation (B, référence SLSQP) ; 4 tests préenregistrés | scénarios synthétiques | Le **PSO bat le GWO** en version A (écart médian à l'optimum 1,16 % contre 2,22 %) ; le contrôleur dégrade le GWO ; rien de significatif en B. **Un solveur classique reste préférable.** |
| **Énergie, données réelles ouvertes** (`results/energy_real/`) | Même question sur données réelles | Autoconsommation (tarif résidentiel plat) ; 30 journées ; 4 tests préenregistrés | solaire PVGIS (Casablanca, satellite) + compteurs de 274 foyers de Londres + tarifs hypothétiques | En version linéaire, une **règle gloutonne de quelques lignes est optimale** sur les 30 journées ; le PSO bat le GWO en B ; le contrôleur dégrade le GWO. |

---

## Démarche et garde-fous méthodologiques

- **Comparaisons équitables** : même budget d'évaluations pour tous les algorithmes, 30 graines, uniquement
  `np.random.default_rng(seed)`, fonctions de test décalées **et** non décalées.
- **Préenregistrement** : pour le contrôleur et les deux études énergie, la famille de comparaisons principales a été
  écrite dans `results/<module>/NOTES.md` et committée **avant** toute exécution (l'historique git en fait foi).
  Tout le reste est déclaré exploratoire.
- **Tests multiples** : Wilcoxon apparié (méthode de Pratt), taille d'effet rang-bisériale signée, Friedman,
  correction de Holm sur des familles déclarées.
- **Pas de fuite temporelle** : variables à t sans information après t, seuils et normalisation appris sur
  l'entraînement seul, purge entre entraînement et test, leave-one-wolf-out, bootstrap par blocs (les trajectoires
  GPS sont autocorrélées : l'hypothèse i.i.d. ne tient pas).
- **Tests qui testent vraiment** : 301 tests pytest qui vérifient la *définition* (énumération brute, calculs à la main,
  transcription littérale du GWO). Chaque relecteur a introduit des erreurs volontaires dans des copies du code
  (normalisation oubliée, transition transposée, fuite d'une variable future, mauvaise unité…) et vérifié qu'au moins
  un test échoue pour chacune.
- **Relecture indépendante** de chaque module avant validation, puis audit final (20 chiffres tirés au hasard,
  tous conformes aux CSV).
- **Honnêteté sur la biologie** : la hiérarchie alpha/beta/delta est une abstraction algorithmique ; une meute
  sauvage est une famille (Mech 1999). Les données synthétiques ne disent rien de vrais loups.

---

## Installation

Python 3.11 ou plus récent (testé avec 3.14).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # numpy, scipy, pandas, scikit-learn, matplotlib, pytest
.venv/bin/python -m pytest tests/ -q                  # 301 tests
```

## Reproduire les résultats

```bash
bash run_all.sh            # tests + tous les scripts en mode rapide (--quick), environ 8 min
bash run_all.sh --full     # puis toutes les campagnes complètes (environ 1 h 35)
```

`run_all.sh` crée ou réutilise `.venv`, vérifie la présence des données réelles, lance `pytest`, puis chaque
`experiments/run_<module>.py`. Un résumé final donne le statut et la durée de chaque étape. Variables facultatives :
`PYTHON=python3.12`, `SKIP_INSTALL=1` (machine hors ligne).

Attention : le mode complet **écrase** `results/<module>/` ; le mode rapide réécrit `results/*/quick/` (sorties de
vérification versionnées, à restaurer avec `git checkout -- results/*/quick`).

Chaque script peut aussi être lancé seul, par exemple :

```bash
.venv/bin/python experiments/run_optim.py --quick
.venv/bin/python experiments/run_control.py --part ablation
.venv/bin/python experiments/run_energy_real.py --workers 4
```

### Durées mesurées des modes complets

| Script | Durée |
|---|---|
| `run_optim.py` (1 800 runs) | 851 s (8 processus) |
| `run_optim.py --diagnostic` (360 runs) | 108 s |
| `run_control.py` (ablation 900 runs + HMM réel) | 1 041 s + 792 s |
| `run_supervised.py` | 2 537 s |
| `run_rl.py` / `run_pde.py` | 61 s / 27 s |
| `run_energy.py` / `run_energy_real.py` | 144 s / 164 s |

---

## Données

Le dossier `data/` n'est **pas versionné**. Sans les fichiers, `run_all.sh` explique comment les obtenir et saute les
étapes concernées.

**Trajectoires GPS de loups**
- « Latham Alberta Wolves », Movebank Data Repository, **doi:10.5441/001/1.7vr1k987**, licence **CC0**.
  Citation : Latham A. D. M. & Boutin S. (2019). Étude d'origine : Latham A. D. M. et al. (2011),
  *Ecological Applications* 21(8):2854-2865.
- Enregistrer le CSV des relevés sous `data/Latham Alberta Wolves.csv`.
- 15 159 relevés de 12 loups (nord-est de l'Alberta, 2006-2007). Les résultats décrivent ces 12 loups, pas les loups en général.

**Application énergie sur données réelles** (téléchargement automatique, environ 45 Mo) :
```bash
.venv/bin/python scripts/fetch_energy_data.py
```
- Solaire : PVGIS 5.3, Joint Research Centre de la Commission européenne (« Data and calculations based on PVGIS – © European Union, Joint Research Centre »), Casablanca 2011-2014, base PVGIS-SARAH3
  (**estimations satellitaires**) — https://re.jrc.ec.europa.eu/api/v5_3/seriescalc
- Consommation : « SmartMeter Energy Consumption Data in London Households », UK Power Networks (Low Carbon London),
  licence **CC BY 4.0** — https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households.
  Les fichiers dérivés de `results/energy_real/` contiennent des agrégats de ces données (attribution ci-dessus).
- Tarifs : grille résidentielle Redal 2023 et décision ANRE 04/26 (loi 82-21) ; leur application à Casablanca et le prix
  de revente en basse tension sont des **hypothèses** (détails et adresses dans `results/energy_real/NOTES.md`).

---

## Structure du dépôt

```
loupgris/             code
  common.py           contrats partagés (états, actions, OptResult, optimiseur, contrôleur)
  gwo.py              GWO et GWO multi-meutes
  baselines.py        PSO à constriction, recherche aléatoire
  benchmarks.py       fonctions de test décalées et non décalées
  stats.py            Wilcoxon (Pratt), Friedman, Holm, rang-bisériale
  hmm.py fuzzy.py controller.py   HMM gaussien, flou de Mamdani, contrôleurs
  data.py models.py   données Latham (pas de 2 h, heure locale, DOP), modèles supervisés
  env.py bandit.py    bandit contextuel (simulation)
  pde.py              diffusion du marquage
  energy.py energy_real.py        application énergie (synthétique, données réelles)
tests/                301 tests pytest (+ tests/reference/ : GWO de référence littéral)
experiments/          run_<module>.py (option --quick) ; diagnostics/ (contrôles du biais, bord du PSO)
scripts/              fetch_energy_data.py
results/<module>/     NOTES.md, CSV, PNG ; quick/ = sorties de vérification
rapport_loup_gris.pdf, presentation_bio_jadfalaq.pdf
run_all.sh            reproduction complète
```

---

## Statut des tests statistiques

| Module | Famille principale | Statut |
|---|---|---|
| Optimisation | 40 comparaisons, Holm(40) — 8 significatives | désignée après avoir vu les résultats (confirmatoire au sens faible) |
| Contrôle | 30 comparaisons, Holm(30) — 8 significatives | préenregistrée |
| Énergie (synthétique) | 4 comparaisons, Holm(4) — 2 significatives | préenregistrée |
| Énergie (données réelles) | 4 comparaisons, Holm(4) — 3 significatives | préenregistrée |
| Supervisé | 96 verdicts, Holm — 31 survivent | exploratoire |
| Bandit | 3 comparaisons | exploratoire (plan non préenregistré) |

## Limites principales

- Une seule dimension (D = 10) et un budget fixe pour l'optimisation ; 5 fonctions de test sans rotation.
- 12 loups d'une seule région ; relevés irréguliers ; positions GPS bruitées ; vitesse apparente (ligne droite entre deux relevés).
- Bandit et territoire de l'EDP : simulations.
- Énergie : quartier simulé à partir de foyers de Londres et du solaire de Casablanca, aucune batterie réelle, tarifs
  hypothétiques, prévision parfaite ; **aucun gain réel démontré** ; un solveur classique reste préférable.
- Aucune garantie générale de convergence vers l'optimum global pour ces métaheuristiques.

## Références

- S. Mirjalili, S. M. Mirjalili, A. Lewis (2014). Grey Wolf Optimizer. *Advances in Engineering Software* 69:46-61.
- P. Niu et al. (2019). *Knowledge-Based Systems* 171:37-43 (biais du GWO vers l'origine).
- L. D. Mech (1999). *Canadian Journal of Zoology* 77:1196-1203.
- A. D. M. Latham et al. (2011). *Ecological Applications* 21(8):2854-2865.
- Données : Latham & Boutin (2019), Movebank, doi:10.5441/001/1.7vr1k987 ; PVGIS (JRC) ; London Datastore (UK Power Networks).
