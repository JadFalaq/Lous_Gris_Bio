# Projet « Loup gris » – cours de bio-algorithmique

Ce projet part du loup gris pour construire, tester et critiquer plusieurs outils :
l'optimiseur Grey Wolf Optimizer (GWO, Mirjalili et al. 2014), une variante multi-meutes, un contrôleur flou + HMM de ses paramètres,
un HMM de « régimes de mouvement » appris sur les trajectoires GPS réelles de 12 loups d'Alberta, des modèles supervisés du pas suivant,
un bandit contextuel sur simulation, une équation de diffusion du marquage olfactif et une application de planification énergétique.
Les comparaisons utilisent le même budget pour tous les algorithmes, 30 graines et des fonctions décalées et non décalées (biais vers l'origine, Niu et al. 2019).
Les résultats principaux sont pour la plupart négatifs et sont rapportés tels quels (voir `results/*/NOTES.md`).

> Les données **SYNTHÉTIQUES** (fonctions de test, simulation du bandit, territoire de l'EDP, application énergie) ne disent rien de vrais loups.
> La hiérarchie alpha/beta/delta est une abstraction algorithmique : une meute sauvage est une famille (Mech 1999).

## Installation

Python 3.11 ou plus récent, `pdflatex` (facultatif, pour le rapport et les slides).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`run_all.sh` fait ces deux étapes automatiquement (`.venv` est créé s'il n'existe pas).
Dépendances : numpy, scipy, pandas, scikit-learn, matplotlib, pytest (versions figées dans `requirements.txt`).

## Commande unique

```bash
bash run_all.sh            # tests + tous les scripts en --quick (vérification) + rapport et slides
bash run_all.sh --full     # idem, puis tous les scripts en mode complet (long, voir les durées ci-dessous)
bash run_all.sh --no-report   # sans compiler le rapport ni les slides
```

Étapes : création ou réutilisation de `.venv` et installation de `requirements.txt` ; vérification de la présence des
données réelles ; `pytest tests/` ; `run_optim.py` (et `--diagnostic`), `run_control.py`, `run_supervised.py`,
`run_rl.py`, `run_pde.py`, `run_energy.py` en `--quick`, puis en mode complet avec `--full` ; compilation de
`report/main.tex` et `livrables/slides/slides.tex` (pdflatex trois fois). Un résumé final donne le statut et la durée de
chaque étape ; le script renvoie un code non nul si une étape échoue. Variables facultatives : `PYTHON=python3.12`
(interpréteur pour créer `.venv`), `SKIP_INSTALL=1` (pas de `pip install`, machine hors ligne).

Attention :
- le mode complet **écrase** les résultats de `results/<module>/` ;
- le mode rapide (`bash run_all.sh`) réécrit les sorties de vérification de `results/*/quick/`, qui sont **versionnées**.
  Pour les restaurer : `git checkout -- results/*/quick`.

## Durées mesurées des modes complets

Mesurées lors des campagnes dont viennent les résultats actuels (machine à 8 cœurs, partagée), lues dans les NOTES et
les CSV de durées :

| Script | Durée mesurée | Source |
|---|---|---|
| `run_optim.py` (1 800 runs) | 851,2 s de temps réel (8 processus) | `results/optim/NOTES.md`, § 0 de l'analyse |
| `run_optim.py --diagnostic` (360 runs) | 108,1 s | `results/optim/diagnostic_decalage/NOTES.md` |
| `run_control.py`, partie ablation (900 runs) | 1 041 s de temps mural actif | `results/control/NOTES.md` |
| `run_control.py`, partie HMM réel | 792 s | `results/control/NOTES.md` |
| `run_supervised.py` | 2 537 s (42 min) | `results/supervised/durees.csv` |
| `run_rl.py` | 61,3 s | `results/rl/durees.csv` |
| `run_pde.py` | 26,8 s | `results/pde/NOTES.md` |
| `run_energy.py` (300 runs + 30 références) | 143,8 s (5 processus) | `results/energy/durees.csv` |

Total des modes complets mesurés : environ 5 560 s, soit 1 h 33 environ. Mode rapide : une exécution de
`bash run_all.sh --no-report` a pris 466 s (7 min 46 s) sur cette machine, dont 92 s de tests et 199 s pour
`run_supervised.py --quick`.

## Structure du dépôt

```
loupgris/            code (contrats partagés dans common.py)
  common.py          STATES, ACTIONS, TRACK_COLUMNS, OptResult, contrats optimiseur et contrôleur
  gwo.py baselines.py benchmarks.py stats.py   GWO, multi-meutes, PSO, recherche aléatoire, fonctions, tests
  hmm.py fuzzy.py controller.py                HMM gaussien, flou de Mamdani, contrôleurs
  data.py models.py                            données Latham, modèles supervisés
  env.py bandit.py                             bandit contextuel (SYNTHÉTIQUE)
  pde.py                                       diffusion du marquage
  energy.py                                    application énergie (SYNTHÉTIQUE)
tests/               pytest (contrats testés par le comportement)
experiments/         run_<module>.py (option --quick), diagnostics/
results/<module>/    CSV, PNG, NOTES.md (en français) ; quick/ = sorties de vérification
report/              rapport LaTeX (main.tex -> main.pdf après compilation)
livrables/           livrables de remise :
  slides/            slides Beamer (slides.tex, slides.pdf, 16 diapositives ; figures lues dans results/)
  FICHE_ORAL.md      22 questions probables, réponses courtes et explications
  ligne_sheet.tsv    les 16 cases du Google Sheet (à coller) ; ligne_sheet.md, même texte avec les sources
data/                données réelles (non versionnées)
run_all.sh           commande unique
```

## Données réelles

- Jeu « Latham Alberta Wolves », Movebank Data Repository, **doi:10.5441/001/1.7vr1k987**, licence **CC0**.
- Citation : Latham A. D. M. & Boutin S. (2019), Movebank Data Repository, doi:10.5441/001/1.7vr1k987.
  Étude d'origine : Latham A. D. M. et al. (2011), *Ecological Applications* 21(8):2854-2865.
- Téléchargement : depuis https://doi.org/10.5441/001/1.7vr1k987, enregistrer le CSV des relevés sous
  `data/Latham Alberta Wolves.csv`. Colonnes utilisées : `individual-local-identifier`, `timestamp` (UTC),
  `location-lat`, `location-long`, `gps:dop`, `gps:fix-type`.
- `data/` n'est **pas versionné** (`.gitignore`). Sans le fichier, `run_all.sh` explique comment l'obtenir, saute
  `run_supervised.py` et la partie HMM réel de `run_control.py`, et le test sur le fichier réel est sauté.
- Contenu (`results/supervised/NOTES.md`) : 15 159 relevés de 12 loups, 2006-2007, nord-est de l'Alberta ; 53,5 % des
  intervalles valent 2 h ± 15 min. Les résultats décrivent ces 12 loups, pas les loups en général.

## Où sont les résultats

| Module | Dossier | Statut |
|---|---|---|
| Optimisation (GWO, multi-meutes, PSO, RS) | `results/optim/` | validé |
| Contrôle (flou, HMM + flou, HMM réel) | `results/control/` | validé |
| RL (bandit contextuel, SYNTHÉTIQUE) | `results/rl/` | validé, exploratoire |
| EDP (diffusion du marquage) | `results/pde/` | validé |
| Supervisé (données Latham) | `results/supervised/` | validé, exploratoire (Holm sur 96 verdicts : `verdict_holm.csv`) |
| Énergie (SYNTHÉTIQUE) | `results/energy/` | validé (4 tests préenregistrés) |

Chaque dossier contient un `NOTES.md` (protocole, résultats, limites), les CSV dont viennent tous les chiffres, et les
figures. `quick/` ne contient que des sorties de vérification, dont on ne tire aucune conclusion.

Documents compilés : le rapport `report/main.pdf` (produit par `run_all.sh` à partir de `report/main.tex`) et les slides
`livrables/slides/slides.pdf`.

## Statut des tests statistiques

- Phase 1 (optimisation) : famille de 40 comparaisons désignée **après** avoir vu les résultats, « confirmatoire au sens
  faible » ; tout le reste est exploratoire.
- Contrôle : 30 comparaisons préenregistrées (plan committé avant exécution), Holm sur 30.
- Énergie : 4 comparaisons préenregistrées, Holm sur 4.
- Bandit : non préenregistré, exploratoire.
- Supervisé : exploratoire (96 verdicts, Holm : 31 survivent).

## Rappel

Les données synthétiques (fonctions de test, bandit, territoire de l'EDP, quartier de l'application énergie) servent à
tester des algorithmes. **Elles ne prouvent rien sur de vrais loups.**
