# Module supervisé : prédiction du pas suivant chez 12 loups d'Alberta

**Données réelles.** Latham A. D. M., Latham M. C., Boyce M. S., Boutin S., « Latham Alberta Wolves »,
Movebank Data Repository, doi:10.5441/001/1.7vr1k987, licence CC0. Fichier :
`data/Latham Alberta Wolves.csv`.

Les résultats décrivent ces 12 loups suivis en 2006-2007, et pas les loups en général. Les traces
SYNTHÉTIQUES ne servent qu'aux tests (`tests/test_supervised.py`).

Commande : `.venv/bin/python experiments/run_supervised.py`. Tous les chiffres ci-dessous viennent des
CSV de ce dossier. La sortie du mode `--quick` est dans `quick/` et ne sert pas de résultat.

## 1. Données

### Fichier et nettoyage (`nettoyage.csv`)
- 15 159 relevés, 12 loups (identifiants 1, 2, 3, 6, 10, 12, 13, 23, 27, 29, 30, 31). `visible = true`
  partout.
- Les timestamps sont en UTC. La colonne `gps:fix-type` vaut 2 (2D, 3 874 relevés) ou 3 (3D, 11 285
  relevés). La médiane de `gps:dop` est 3.8 et son maximum 25.
- Le nettoyage ne retire **aucune ligne**, à aucune étape et pour aucun loup :
  - invisibles : 0 ;
  - doublons (wolf_id, timestamp) : 0 ;
  - coordonnées impossibles : 0 ;
  - pics de vitesse > 10 km/h à l'aller ET au retour : 0.
- La vitesse maximale entre relevés consécutifs est de 8.8 km/h. L'export Movebank semble déjà filtré.

### Fréquence réelle des relevés (`frequence_releves.csv`, `intervalles_classes.csv`, `intervalles.png`)
Intervalles entre relevés consécutifs :

| Classe | Part | Nombre |
|---|---|---|
| 2 h ± 15 min | 53.5 % | 8 106 |
| < 1 h 45 | 21.6 % | 3 269 |
| > 2 h 15 | 24.9 % | 3 772 |

- **< 1 h 45** : presque uniquement un rythme de 45 min, chez les loups 1, 3, 6 et 10, d'avril à juin
  2006. Avec la règle « 2 h ± 15 min entre relevés consécutifs », ces périodes ne donnent aucun pas.
  Elles ne sont pas rééchantillonnées (voir Limites).
- **> 2 h 15** : relevés manqués (4 h, 6 h, ...) et trous.

### Pas valides (`pas_par_loup.csv`)
- Analyse principale : 8 106 pas valides en 2 155 segments. La longueur médiane d'un segment est de 2 pas.
- Sensibilité DOP ≤ 6 : 5 208 pas.
- Pas valides par loup (tous les relevés) :

| Loup | 1 | 2 | 3 | 6 | 10 | 12 | 13 | 23 | 27 | 29 | 30 | 31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pas valides | 912 | 1 004 | 957 | 290 | 625 | 146 | 712 | 444 | 597 | 252 | 1 146 | 1 021 |

- Échantillons : un échantillon est un pas qui a un pas suivant dans le même segment. Il y en a 5 951
  (3 144 avec DOP ≤ 6).
- Découpage temporel :
  - tous les relevés : 4 152 en train, 1 645 en test ;
  - DOP ≤ 6 : 2 186 en train, 857 en test.

### Choix de préparation (`loupgris/data.py`)
- **Distance** : haversine sur une sphère de rayon 6 371 008.8 m. L'écart à l'ellipsoïde reste sous
  0.5 %.
- **Pas très court** : moins de 50 m. Sur les pas de 2 h, la longueur a son mode à 4-8 m, ce qui
  correspond au mode de Rayleigh, donc à environ 6 m de bruit pour un loup immobile en fix 3D.
  - Les pas qui impliquent un fix 2D sont environ deux fois plus bruités : pour les pas de moins de
    100 m, la médiane vaut 22 m contre 13 m en 3D-3D.
  - Le seuil de 50 m vaut environ 8 σ en 3D et laisse de la marge pour les fix 2D.
  - 38 % des pas sont courts. L'angle de virage est NaN si le pas courant ou le pas précédent est
    court, ou en début de segment.
- **Heure locale** : America/Edmonton, avec zoneinfo. L'heure d'été 2006 commence le 2 avril. Celle de
  2007 commence le 11 mars (nouvelle règle canadienne). Les deux cas sont testés.

## 2. Protocole (fixé avant l'exécution complète, `loupgris/models.py`)

### Cibles à t + 1
La cible est le pas k + 1 du même segment. Aucune cible n'enjambe une coupure.
- **sursaut** : v > q80 du train. q80 = 974 m/h dans le découpage temporel.
- **classe3** : tertiles du train, 16.8 et 407.9 m/h.
- **logv** : ln(1 + v), avec v en m/h.

Les seuils sont réappris dans chaque pli LOWO (q80 de 930 à 1 009 m/h).

### Variables à t
- 20 variables, calculées sur au plus 6 pas (12 h) du même segment se terminant à t :
  - log-vitesses retardées, moyenne et max ;
  - cosinus du virage ;
  - rectitude et distance nette ;
  - part de pas courts ;
  - heure locale et jour de l'année (sin/cos) ;
  - DOP et type du relevé à t.
- Imputation et standardisation sont apprises sur le train seul.

### Découpages
- **Temporel, par loup** :
  - coupure au quantile 70 % des temps de décision ;
  - train = cible finie avant la coupure ;
  - test = fenêtre de variables commençant au moins **48 h** après la coupure.
- **Pourquoi 48 h** (`acf_logv_train.csv`, `acf_logv_train.png`, calculés sur la partie train) :
  - la purge doit couvrir au moins la fenêtre et l'horizon (14 h) ;
  - l'autocorrélation de ln(1 + v) vaut 0.40 à 2 h, 0.075 à 4 h et moins de 0.01 de 6 h à 12 h ;
  - il reste une composante journalière (0.15-0.17 à 24-26 h, 0.12 à 48 h, 0.17 à 72 h). C'est un
    rythme prévisible, que la variable « heure » modélise, et non une fuite. Aucune purge finie ne
    l'annule.
- **Leave-one-wolf-out** : 12 plis. Les loups d'une même meute ne sont jamais suivis en même temps
  (1 et 2, 6 et 23, 29 et 30).

### Modèles
Les hyperparamètres sont fixés a priori. Aucun réglage n'est fait, ni sur le test ni sur une validation.
- **Majorité** : constante du train.
- **Persistance** : la valeur à t+1 est prédite égale à celle à t (vitesse, classe, sursaut). Le score
  AUC est v_t.
- **Logistique / softmax** : C = 1. **Ridge** : α = 1.
- **MLP** : 1 couche cachée de 8 unités tanh, pénalité L2 α = 1e-3. Ses poids sont optimisés de deux
  façons, sur le **même objectif** (le test `test_objectif_gwo_identique_a_sklearn` vérifie l'égalité
  avec `loss_` de scikit-learn) :
  - par `gwo_optimize` : 30 loups, domaine [-3, 3]^D, **budget de 20 000 évaluations** (3 000 en
    `--quick`), graine 0 ;
  - par gradient (Adam, 500 époques au plus, graine 0).
- Le seuil de décision binaire des modèles probabilistes maximise le F1 **sur le train**.

### Métriques et intervalles
- Métriques :
  - sursaut : F1, AUC, BA ;
  - classe3 : F1 macro, AUC macro un-contre-tous, BA ;
  - logv : MAE, RMSE (en unités de ln(1 + m/h)).
- Intervalles à 95 % : bootstrap par blocs mobiles de 12 échantillons, stratifié par loup, 1 000
  rééchantillons, **apparié** entre modèles.
- En LOWO, un second intervalle vient d'un bootstrap **par loups** (12 loups tirés avec remise). Il
  inclut la variabilité entre individus.
- Le verdict compare chaque modèle à la **meilleure** des deux références naïves pour la métrique
  considérée (`verdict_references_naives.csv`).

## 3. Résultats, analyse principale (tous les relevés)

Format : valeur [IC 95 %] (`metriques.csv`, `metriques_tous.png`).

### Découpage temporel avec purge

| Cible | Métrique | Majorité | Persistance | Logistique/softmax/Ridge | MLP-GWO | MLP-gradient |
|---|---|---|---|---|---|---|
| sursaut | F1 | 0.000 | **0.486** [0.436, 0.535] | 0.484 [0.443, 0.527] | 0.442 [0.404, 0.484] | 0.439 [0.403, 0.485] |
| sursaut | AUC | 0.500 | **0.735** [0.703, 0.765] | 0.718 [0.685, 0.746] | 0.705 [0.678, 0.737] | 0.714 [0.687, 0.744] |
| sursaut | BA | 0.500 | 0.678 [0.645, 0.704] | **0.688** [0.660, 0.714] | 0.661 [0.635, 0.686] | 0.656 [0.628, 0.683] |
| classe3 | F1 | 0.169 | **0.515** [0.491, 0.540] | 0.501 [0.476, 0.526] | 0.487 [0.467, 0.509] | 0.480 [0.451, 0.506] |
| classe3 | AUC | 0.500 | 0.637 [0.619, 0.656] | **0.671** [0.652, 0.692] | 0.661 [0.644, 0.684] | 0.663 [0.640, 0.683] |
| classe3 | BA | 0.333 | **0.515** [0.491, 0.540] | 0.505 [0.480, 0.529] | 0.492 [0.473, 0.515] | 0.480 [0.450, 0.506] |
| logv | MAE | 2.059 | 1.801 [1.718, 1.878] | 1.782 [1.738, 1.835] | 1.785 [1.736, 1.838] | **1.781** [1.736, 1.840] |
| logv | RMSE | 2.299 | 2.459 [2.367, 2.550] | **2.071** [2.025, 2.125] | 2.072 [2.021, 2.125] | 2.089 [2.037, 2.150] |

### Leave-one-wolf-out (prédictions des 12 plis regroupées)

| Cible | Métrique | Majorité | Persistance | Logistique/softmax/Ridge | MLP-GWO | MLP-gradient |
|---|---|---|---|---|---|---|
| sursaut | F1 | 0.000 | 0.456 [0.429, 0.488] | **0.476** [0.453, 0.504] | 0.462 [0.438, 0.490] | 0.465 [0.443, 0.493] |
| sursaut | AUC | 0.495 | 0.725 [0.709, 0.744] | **0.730** [0.714, 0.749] | 0.725 [0.708, 0.744] | 0.726 [0.708, 0.743] |
| sursaut | BA | 0.500 | 0.660 [0.645, 0.677] | **0.681** [0.666, 0.699] | 0.672 [0.656, 0.689] | 0.674 [0.659, 0.691] |
| classe3 | F1 | 0.167 | **0.512** [0.498, 0.525] | 0.502 [0.487, 0.513] | 0.485 [0.472, 0.497] | 0.492 [0.478, 0.504] |
| classe3 | AUC | 0.485 | 0.633 [0.623, 0.643] | 0.673 [0.661, 0.682] | 0.661 [0.650, 0.671] | **0.675** [0.663, 0.685] |
| classe3 | BA | 0.333 | **0.511** [0.498, 0.524] | 0.510 [0.496, 0.521] | 0.493 [0.481, 0.504] | 0.496 [0.483, 0.509] |
| logv | MAE | 2.038 | 1.836 [1.797, 1.881] | 1.772 [1.743, 1.803] | 1.768 [1.738, 1.799] | **1.764** [1.738, 1.795] |
| logv | RMSE | 2.282 | 2.485 [2.440, 2.539] | **2.075** [2.047, 2.108] | 2.081 [2.051, 2.113] | 2.094 [2.066, 2.129] |

En LOWO, l'AUC de la majorité n'est pas exactement 0.5 : la constante change d'un pli à l'autre.

## 4. Les références naïves sont-elles battues ? (`verdict_references_naives.csv`, `verdict_holm.csv`)

Pour chaque métrique, la référence est la meilleure des deux références naïves. Le « gain » est
l'écart en faveur du modèle, avec son IC 95 % apparié.

### Statut statistique : verdicts EXPLORATOIRES
Les 96 verdicts (2 analyses × 2 découpages × 8 métriques × 3 modèles) n'ont pas d'hypothèse
principale fixée à l'avance. Ils sont **exploratoires** : un IC 95 % qui exclut 0 ne suffit pas à
conclure, vu le nombre de comparaisons.

### Correction de Holm (`verdict_holm.csv`)
- **p par approximation normale**, déclarée comme approximation : se = (haut − bas) / 3.92 à partir
  de l'IC percentile du bootstrap apparié, z = gain / se, p bilatéral.
  - Ce calcul se fait sans relancer le mode complet. L'IC percentile pouvant être asymétrique, p et IC
    peuvent diverger légèrement. Exemple : AUC du sursaut en temporel, logistique : l'IC exclut 0 de
    justesse, mais p ≈ 0.058.
- **Deux familles** corrigées séparément par Holm, au seuil familial de 5 % :
  - les 96 verdicts avec l'IC par blocs : **31 survivent** (sur 59 dont l'IC excluait 0) ;
  - les 48 verdicts LOWO avec l'IC par loups : **16 survivent** (sur 28).
- Dans la suite, « significatif » signifie : survit à Holm. Les autres écarts sont seulement
  **indicatifs**.

### Réponse courte

**Non pour les classifications, oui seulement en partie pour la régression.**

Après correction de Holm, ce qui est établi :
- le RMSE de logv est meilleur que la constante, partout ;
- l'AUC macro à trois classes est meilleure que la persistance (linéaire en temporel ; les trois
  modèles en LOWO) ;
- la MAE de logv est meilleure que la persistance en LOWO, mais pas avec l'IC par loups ;
- la BA du sursaut en LOWO est meilleure avec la logistique, mais pas avec l'IC par loups.

Aucun modèle ne bat la persistance sur le F1 ou la BA à trois classes. Aucun ne la bat sur une
métrique du sursaut en temporel.

### Sursaut (binaire), référence = persistance
- **Découpage temporel : non battue.**
  - Aucun modèle ne fait mieux que la persistance, sur aucune métrique.
  - AUC : logistique −0.017 [−0.035, −0.001], MLP-GWO −0.029 [−0.049, −0.005]. Les IC excluent 0,
    mais **ces écarts ne survivent pas à Holm** (p_holm de 1.0 et 0.50) : ils sont seulement
    indicatifs.
  - F1 et BA : différences non distinguables de 0 (logistique BA +0.011 [−0.014, +0.038]).
- **LOWO** : la logistique gagne d'environ 2 points, de façon indicative.
  - F1 : +0.019 [+0.004, +0.036]. Ne survit pas à Holm (p_holm 0.83).
  - BA : +0.021 [+0.010, +0.032]. **Survit à Holm** (p_holm 0.014), mais pas avec l'IC par loups
    [+0.006, +0.040] (p_holm 0.44).
  - AUC : non distinguable (+0.005 [−0.002, +0.012]).
  - Les deux MLP ne se distinguent pas de la persistance. La BA du MLP-gradient avec l'IC par loups,
    [+0.001, +0.030], ne survit pas à Holm.

### Trois classes, référence = persistance
- **F1 macro et BA : persistance non battue, quel que soit le découpage.** Les MLP font moins bien
  (exemple en temporel : MLP-GWO F1 −0.029 [−0.046, −0.010]). Après Holm, seuls les écarts en LOWO
  restent significatifs :
  - F1 du MLP-GWO (IC par blocs et par loups) ;
  - F1 et BA du MLP-gradient (IC par loups).
  - En temporel, aucun de ces écarts ne survit.
- **AUC macro : meilleure que la persistance.**
  - Temporel : logistique +0.034 [+0.020, +0.049], **seule à survivre à Holm**. MLP-GWO +0.024
    [+0.011, +0.041] et MLP-gradient +0.026 [+0.005, +0.042] ne survivent pas (p_holm 0.07 et 0.35).
  - LOWO : +0.028 à +0.042. Les trois modèles survivent à Holm, avec les deux types d'IC.
  - Lecture : les modèles classent mieux en probabilité, mais leur classe la plus probable n'est pas
    meilleure que « même classe qu'au pas précédent ».

### Log-vitesse
- **RMSE** : la référence est la constante, car la persistance est pire (2.46).
  - Battue par tous les modèles, d'environ 0.21-0.23 (environ 10 %). Survit à Holm dans tous les cas.
  - Temporel : Ridge +0.228 [+0.184, +0.272]. LOWO : Ridge +0.207 [+0.185, +0.231], IC par loups
    [+0.171, +0.239].
- **MAE** : la référence est la persistance.
  - **Temporel : non battue.** Ridge +0.019 [−0.053, +0.076], MLP-GWO +0.016 [−0.058, +0.080],
    MLP-gradient +0.020 [−0.056, +0.077].
  - **LOWO : battue d'environ 0.07** (environ 4 %). Ridge +0.064 [+0.033, +0.097] ; MLP-gradient
    +0.072 [+0.039, +0.107].
  - Ces gains survivent à Holm avec l'IC par blocs. Avec l'IC par loups (Ridge [+0.001, +0.123]), ils
    ne survivent pas (p_holm de 0.54 à 0.94) : le gain n'est pas établi pour un nouveau loup.

### Par loup (LOWO, `lowo_par_loup.csv`)
- Logistique contre persistance, sursaut F1 : meilleure pour 11 loups sur 12.
- Ridge contre persistance, logv MAE : meilleur pour 7 loups sur 12 seulement.
- Ridge contre persistance, logv RMSE : meilleur pour 12 loups sur 12.
- Softmax contre persistance, classe3 F1 : meilleur pour 2 loups sur 12.

### Conclusion
La quasi-totalité de l'information exploitable se trouve dans la vitesse du pas courant (persistance)
et dans le rythme journalier.

Les gains sur la persistance sont faibles et instables : 2 à 4 points d'AUC ou de BA, et environ 4 %
de MAE en LOWO, seulement pour certaines métriques et certains découpages.

Le seul gain net et robuste est celui du RMSE de logv, environ 10 %. Il est obtenu contre la
**constante**, et pas contre la persistance, dont le RMSE est encore plus mauvais.

Les MLP ne font pas mieux que le modèle linéaire.

## 5. Sensibilité DOP ≤ 6

Avec DOP ≤ 6, il reste 5 208 pas et 3 144 échantillons, soit environ 47 % de données en moins.

- **Découpage temporel** : les modèles appris font moins bien que la persistance.
  - Exemple sursaut F1 : persistance 0.507, logistique 0.442 (gain −0.065 [−0.115, −0.012]). **Ne
    survit pas à Holm** (p_holm 0.66).
  - Survivent à Holm (moins bons que la persistance) :
    - MLP-gradient sur le F1 et l'AUC du sursaut ;
    - les deux MLP sur le F1 et la BA à trois classes (exemple : MLP-GWO F1 −0.084 [−0.112, −0.051]).
  - Les AUC du sursaut de la logistique et du MLP-GWO ne survivent pas.
  - L'AUC à trois classes n'est plus distinguable de la persistance.
  - Le RMSE de logv reste meilleur que la constante (+0.13 à +0.22) et survit à Holm.
- **LOWO** :
  - classe3 AUC : battu. Survivent : la logistique (IC par blocs et par loups) et le MLP-GWO (IC par
    loups).
  - logv RMSE : battu, et survit à Holm.
  - logv MAE (MLP-GWO +0.060, IC par loups [+0.010, +0.121]) : **ne survit pas à Holm**.
  - Les F1 et BA à trois classes sont moins bons que la persistance. Survivent à Holm : le F1 des deux
    MLP et la BA du MLP-gradient.
- **Conclusion** :
  - Le filtre DOP ne change pas le verdict principal : pas de gain contre la persistance en
    classification, gain du RMSE contre la constante.
  - Il réduit l'échantillon de 47 % et dégrade les modèles appris en découpage temporel.
  - On ne peut pas en conclure que le gain modeste observé avec tous les relevés n'est pas un artefact
    de relevés imprécis. La sensibilité mélange la précision et la taille de l'échantillon. Elle
    montre seulement que garder les relevés de DOP > 6 ne crée pas de gain qui disparaîtrait avec des
    relevés précis : les gains établis (RMSE, AUC trois classes en LOWO) persistent.

## 6. Biais-variance (`biais_variance.csv`, `biais_variance.png`)

### Protocole
- Découpage temporel, tous les relevés, test fixe.
- B = 30 entraînements sur des rééchantillons du train : bootstrap par blocs de 12, stratifié par loup.
  Chaque rééchantillon a sa graine.
- Les seuils des cibles sont fixés à ceux du train d'origine, pour que y ne change pas.
- Perte quadratique :
  - EQM sur logv ;
  - score de Brier pour sursaut ;
  - Brier multi-classes pour classe3.
- Pour chaque point, on utilise l'identité exacte mean_b (f_b − y)² = (f̄ − y)² + mean_b (f_b − f̄)².
- Le terme (f̄ − y)² contient biais² + bruit irréductible : on ne peut pas les séparer sans connaître
  E[y|x].
- Second protocole, « graines » : même train, 30 graines. Il isole la variance due à l'optimiseur.

### Résultats

| Cible | Modèle | Perte | Biais² + bruit | Variance (bootstrap) | Variance (graines seules) |
|---|---|---|---|---|---|
| sursaut | majorité | 0.162 | 0.162 | 0.0001 | – |
| sursaut | persistance | 0.208 | 0.208 | 0 | – |
| sursaut | logistique | 0.1445 | 0.1435 | 0.0011 | – |
| sursaut | MLP-GWO | 0.147 | 0.142 | 0.0059 | 0.0030 |
| sursaut | MLP-gradient | 0.160 | 0.141 | **0.0197** | 0.0066 |
| classe3 | softmax | 0.610 | 0.606 | 0.0039 | – |
| classe3 | MLP-GWO | 0.617 | 0.602 | 0.0157 | 0.0104 |
| classe3 | MLP-gradient | 0.641 | 0.599 | **0.0423** | 0.0152 |
| logv | constante | 5.289 | 5.287 | 0.0021 | – |
| logv | persistance | 6.046 | 6.046 | 0 | – |
| logv | Ridge | 4.310 | 4.289 | 0.0218 | – |
| logv | MLP-GWO | 4.365 | 4.222 | 0.143 | 0.075 |
| logv | MLP-gradient | 4.674 | 4.222 | **0.451** | 0.177 |

### Lecture
- Les MLP ont un terme biais² + bruit légèrement plus bas que le modèle linéaire (4.22 contre 4.29
  sur logv). Leur variance est bien plus grande, de 4 à 20 fois celle du linéaire, et elle annule ce
  gain.
- Le MLP-GWO a moins de variance que le MLP-gradient. Il optimise aussi moins bien (voir section 7).
  **Hypothèse, non testée ici** : son arrêt précoce de fait agirait comme une régularisation.
- La graine seule explique une part importante de la variance des MLP : de 51 à 66 % pour le
  GWO, de 34 à 39 % pour le gradient.
- Le terme biais² + bruit domine partout. Le bruit irréductible du pas suivant est grand.

## 7. MLP-GWO contre MLP-gradient : qualité d'optimisation (`ajustements.csv`, `convergence_mlp_gwo.png`)

- Même objectif dans les deux cas. Sur les 78 ajustements (2 analyses × 13 découpages × 3 cibles), le
  GWO finit **toujours** au-dessus du gradient : écart moyen +0.034, de +0.007 à +0.083.
- Découpage temporel :

| Cible | Objectif GWO (20 000 évaluations) | Objectif gradient |
|---|---|---|
| sursaut | 0.425 | 0.403 |
| classe3 | 1.008 | 0.968 |
| logv | 0.404 | 0.388 |

- Durée par ajustement (machine partagée, 4 processus) :
  - découpage temporel, analyse principale : GWO 31-68 s, gradient 7-11 s ;
  - sur l'ensemble des 390 ajustements : GWO 6 à 82 s, gradient 2 à 18 s (`ajustements.csv`,
    colonne `duree_s`).
- **Non-convergence d'Adam** : 8 ajustements du MLP par gradient sur 78 se sont arrêtés à la limite de
  500 époques (`n_iter_adam` = 500 ; ConvergenceWarning de scikit-learn).
  - Analyse principale : LOWO pli 31, logv.
  - Analyse DOP ≤ 6 : temporel sursaut et classe3 ; LOWO plis 1, 2 et 6 (classe3), 29 et 3 (sursaut).
  - Leur objectif final est malgré tout plus bas que celui du GWO.
- Sur cette tâche de dimension 177 à 195, le GWO est donc un optimiseur moins bon et plus lent que le
  gradient. Sur le test, il fait jeu égal avec le gradient en régression et en sursaut LOWO, et fait
  un peu moins bien à trois classes.

## 8. Durées mesurées (`durees.csv`)

Temps monotone (`time.perf_counter`) :

| Mode | Ajustements | Bootstrap | Biais-variance | Total |
|---|---|---|---|---|
| Complet | 720 s | 331 s | 1 465 s | **2 537 s (42 min)** |
| `--quick` | – | – | – | 594 s |

- Le temps « réel » du shell pour le mode complet (917 min) inclut une mise en veille de la machine
  pendant la nuit ; il ne mesure pas le calcul.
- La machine était partagée avec d'autres calculs pendant l'exécution.
- Le protocole n'a pas été réduit.

## 9. Limites

- **12 loups, 2006-2007, nord-est de l'Alberta.** Ces résultats ne se généralisent pas à d'autres
  loups.
- **Les IC par blocs conditionnent sur ces 12 loups.** L'IC par loups, en LOWO, est plus large mais
  repose sur 12 grappes seulement : c'est une approximation grossière.
- **Pas rééchantillonnés à 2 h exclus.** Le rythme de 45 min (avril-juin 2006, loups 1, 3, 6, 10)
  n'est pas sous-échantillonné. La période de mise bas est donc sous-représentée.
- **Segments courts** (médiane de 2 pas), car 25 % des intervalles dépassent 2 h 15. Les fenêtres de
  6 pas sont rarement pleines.
- **Le seuil de 50 m des pas courts** est justifié par la distribution observée et non par un essai
  statique du collier. 38 % des pas sont courts : les angles de virage sont souvent indéfinis.
- **Seuil binaire au F1 maximal sur le train** : choisi en échantillon, donc légèrement optimiste pour
  le train, sans effet de fuite sur le test.
- **Un seul découpage temporel** (70/30 par loup) et une seule graine (0) pour les tableaux
  principaux. La dispersion due aux graines est quantifiée en section 6.
- **Hyperparamètres fixés a priori**, sans validation. Un réglage honnête, par validation imbriquée
  temporelle, pourrait changer les MLP, mais pas, a priori, le constat principal.
- **La persistance de « probabilité »** (0/1) a un score de Brier défavorable par construction : la
  comparaison Brier mesure surtout la calibration.
- **Biais et bruit ne sont pas séparés** dans la décomposition.
- **La sensibilité DOP ≤ 6** retire 47 % des pas et crée de nouvelles coupures. Elle mélange l'effet
  de la précision et celui de la taille de l'échantillon.
