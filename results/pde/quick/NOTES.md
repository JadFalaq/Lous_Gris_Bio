# Module EDP – marquage olfactif – NOTES

Équation de réaction-diffusion ∂c/∂t = D Δc − λ c + s. Le volet numérique (sections 1 à 3) vérifie le solveur contre des solutions exactes ; le volet « territoire » est une illustration SYNTHÉTIQUE à paramètres arbitraires.

<!-- DEBUT RESULTATS AUTO (généré par experiments/run_pde.py) -->

## Résultats – mode quick

**Mode --quick : grilles réduites, vérification que le script tourne.**

Durées mesurées : analytique 0,1 s, convergence 3,9 s, instabilite 2,7 s, territoire 1,0 s, total 7,7 s.

### Modèle et schéma
∂c/∂t = D Δc − λ c + s sur [0, L]², flux nul aux bords. Grille à centres de mailles (N × N, h = L/N), laplacien à 5 points, mailles fantômes miroirs (Neumann), Euler explicite. Contrainte imposée par le code : Δt ≤ 1/(4D/h² + λ) (sinon `ValueError`, sauf `allow_unstable=True`). Elle garantit un coefficient central 1 − Δt(4D/h² + λ) ≥ 0, donc la positivité et la stabilité.

### 1. Solution analytique en cosinus (`erreurs_analytiques.csv`)
c = cos(kπx/L) cos(mπy/L) exp(−(D(k² + m²)π²/L² + λ)t), s = 0, D = 1, λ = 2, L = 1, t = 0,02, N = 32, Δt ≈ 0,5 × limite.

| (k, m) | erreur max | erreur max relative | erreur L2 | écart au schéma exact (1 + Δt μ_h)^n |
|---|---|---|---|---|
| (1, 0) | 1,04e-05 | 1,33e-05 | 7,39e-06 | 2,2e-15 |
| (1, 2) | 1,85e-04 | 5,20e-04 | 9,31e-05 | 1,1e-15 |
| (2, 2) | 5,74e-04 | 2,92e-03 | 2,90e-04 | 1,9e-16 |
| (3, 1) | 8,74e-05 | 6,57e-04 | 4,38e-05 | 6,4e-16 |
| (0, 4) | 3,85e-04 | 9,63e-03 | 2,78e-04 | 1,7e-16 |

La dernière colonne compare la solution numérique à la solution EXACTE du schéma discret (le mode cosinus est un vecteur propre du laplacien discret de Neumann) : l'écart est au niveau de l'arrondi, ce qui vérifie le stencil, le bord et le terme λ. La solution analytique est retrouvée (erreur relative ≤ 9,6e-03).

### 2. Ordres de convergence (`convergence.csv`)

- **Espace** (D = 1, λ = 1, mode (1, 2), t = 0,02, Δt fixe = 2,44e-05, N = 8, 16, 32) : pente globale **2,112** (attendue 2) ; ordres locaux 1,959, 2,265 ; pente de la seule part spatiale 1,934. Sur la grille la plus fine, la part temporelle (2,2e-04, constante car Δt est fixe) n'est plus négligeable devant la part spatiale et de signe opposé : le dernier ordre local est gonflé pour cette raison ; la pente de la part spatiale seule est la mesure propre.
- **Temps** (N = 16, mode (2, 3), λ = 2, Δt = limite / 2^j, j = 0..3, référence = solution semi-discrète exacte, donc erreur purement temporelle) : pente **0,982** (attendue 1) ; ordres locaux 0,967, 0,984, 0,992.
- **Combiné, Δt = 0,5 × limite** (Δt ∝ h² ; r = DΔt/h² = 0,125 pour N ≥ 16, mais 0,116 à N = 8 car le nombre de pas est arrondi à l'entier supérieur) : pente globale 1,308 ; ordres locaux 0,649, 1,966. Les ordres locaux valent environ 2 dès N = 16 : la pente globale de 1,308 vient du seul point N = 8. Explication : la part spatiale (pente 1,934) et la part temporelle (pente 1,879) sont chacune d'ordre 2 en h mais de signes opposés (le laplacien discret sous-estime la décroissance, Euler explicite la surestime). Au premier ordre, elles s'annulent pour r* = D²(k⁴ + m⁴)π⁴ / [6 (D(k² + m²)π² + λ)²] = 0,109 sur le mode (1, 2) avec λ = 1 (0,113 sans λ). Au r utilisé (0,125), le terme en h² n'est pas annulé mais réduit à environ 15 % de la part spatiale seule : l'erreur totale reste d'ordre 2, avec une petite constante. À N = 8 seulement, r = 0,116 est plus proche de r* (résidu ≈ 7 %) : la compensation y est presque complète et les termes d'ordre supérieur dominent, d'où l'ordre local de 0,649.
- **Combiné, Δt = 0,25 × limite** (r ≈ 0,0625, sans compensation ; cas AJOUTÉ après avoir constaté la compensation ci-dessus) : pente **1,978** (attendue 2) ; ordres locaux 1,973, 1,983.

| étude | N | Δt | erreur max | part spatiale | part temporelle |
|---|---|---|---|---|---|
| espace | 8 | 2,439e-05 | 1,410e-02 | 1,430e-02 | 1,961e-04 |
| espace | 16 | 2,439e-05 | 3,628e-03 | 3,846e-03 | 2,182e-04 |
| espace | 32 | 2,439e-05 | 7,548e-04 | 9,788e-04 | 2,240e-04 |
| temps | 16 | 9,747e-04 | 2,673e-03 | 1,670e-03 | 4,343e-03 |
| temps | 16 | 4,873e-04 | 5,522e-04 | 1,670e-03 | 2,222e-03 |
| temps | 16 | 2,437e-04 | 5,467e-04 | 1,670e-03 | 1,123e-03 |
| temps | 16 | 1,218e-04 | 1,105e-03 | 1,670e-03 | 5,644e-04 |
| combine_0.5 | 8 | 1,818e-03 | 8,802e-04 | 1,430e-02 | 1,518e-02 |
| combine_0.5 | 16 | 4,878e-04 | 5,612e-04 | 3,846e-03 | 4,407e-03 |
| combine_0.5 | 32 | 1,220e-04 | 1,436e-04 | 9,788e-04 | 1,122e-03 |
| combine_0.25 | 8 | 9,524e-04 | 6,493e-03 | 1,430e-02 | 7,805e-03 |
| combine_0.25 | 16 | 2,439e-04 | 1,654e-03 | 3,846e-03 | 2,192e-03 |
| combine_0.25 | 32 | 6,098e-05 | 4,183e-04 | 9,788e-04 | 5,605e-04 |

Figure : `convergence.png`.

### 3. Instabilité au-delà de la limite (`instabilite.csv`, `instabilite.png`)
N = 32, D = 1, λ = 0,1, dépôt ponctuel de masse 1 au centre, 200 pas. Δt_max = 1/(4D/h² + λ) = 2,4413e-04 ; seuil de stabilité de von Neumann exact pour cette grille 2/(λ + 8D/h² cos²(π/2N)) = 1,00243 × Δt_max (un peu au-dessus : la borne imposée est suffisante et garantit en plus la positivité).

| Δt / limite | max abs final | min global | 1er pas avec c < 0 | |g| prédit (mode max) | croissance observée par pas | masse finale / attendue |
|---|---|---|---|---|---|---|
| 0,95 | 1,737e+00 | 0,000e+00 | aucun | 0,8954 | 0,9934 | 1,000000 |
| 1,00 | 3,236e+00 | 0,000e+00 | aucun | 0,9952 | 0,9932 | 1,000000 |
| 1,02 | 4,114e+03 | -4,092e+03 | 1 | 1,0351 | 1,0326 | 1,000000 |
| 1,05 | 3,156e+08 | -3,141e+08 | 1 | 1,0949 | 1,0923 | 1,000000 |
| 1,10 | 1,192e+16 | -1,186e+16 | 1 | 1,1947 | 1,1917 | 0,848294 |

Au-delà de la limite, le mode le plus raide (damier, (−1)^(i+j)) est amplifié d'un facteur |g| > 1 à chaque pas : max |c| explose et le champ devient négatif dès le premier pas (coefficient central < 0). La croissance observée sur la seconde moitié rejoint |g| prédit à 0,3 % près (écart systématique de 0,24 à 0,25 %, l'observation restant légèrement sous la prédiction). À Δt = limite exactement, le coefficient central est nul en arithmétique exacte ; en flottants, le minimum vaut 0,00e+00, soit 0,0e+00 × max |c0| : erreur d'arrondi, pas une perte de positivité (aucune valeur négative à 0,95 × limite). Masse : en arithmétique exacte, Σ Δ_h c = 0 quel que soit Δt, donc la masse suit (1 − λΔt)^n même au-delà de la limite (le damier est de somme nulle) ; c'est bien le cas jusqu'à 1,02 × limite (rapport 1,000000). À 1,05 et 1,10 × limite, le rapport s'écarte de 1 uniquement parce que la somme de valeurs de ±1e17 à ±1e32 perd toute précision en flottants (erreur d'arrondi ≈ 1e-16 × max |c|). Conclusion : la conservation de la masse ne détecte pas l'instabilité ; seuls la croissance de max |c| et la perte de positivité la révèlent.

### 4. Illustration SYNTHÉTIQUE d'un territoire marqué (`territoire.csv`, `territoire_synthetique.png`)
Dépôt le long d'un anneau (frontière) et à un site central, D = 0.002, λ = 0.5, N = 48, T = 10,03. Minimum global 0,00e+00 (≥ 0) ; écart relatif maximal au bilan de masse exact M(n+1) = (1 − λΔt) M(n) + Δt h² Σ s : 3,6e-16 (arrondi machine) ; masse finale 0,1534 contre masse stationnaire h² Σ s / λ = 0,1544 ; longueur de diffusion √(D/λ) = 0,063. Paramètres arbitraires : c'est une illustration du solveur, pas un modèle calibré de marquage par de vrais loups.

<!-- FIN RESULTATS AUTO -->
