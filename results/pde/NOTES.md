# Module EDP – marquage olfactif – NOTES

Équation de réaction-diffusion ∂c/∂t = D Δc − λ c + s. Le volet numérique (sections 1 à 3) vérifie le solveur contre des solutions exactes ; le volet « territoire » est une illustration SYNTHÉTIQUE à paramètres arbitraires.

<!-- DEBUT RESULTATS AUTO (généré par experiments/run_pde.py) -->

## Résultats – mode complet

Durées mesurées : analytique 1,1 s, convergence 21,4 s, instabilite 2,3 s, territoire 2,1 s, total 26,8 s.

### Modèle et schéma
∂c/∂t = D Δc − λ c + s sur [0, L]², flux nul aux bords. Grille à centres de mailles (N × N, h = L/N), laplacien à 5 points, mailles fantômes miroirs (Neumann), Euler explicite. Contrainte imposée par le code : Δt ≤ 1/(4D/h² + λ) (sinon `ValueError`, sauf `allow_unstable=True`). Elle garantit un coefficient central 1 − Δt(4D/h² + λ) ≥ 0, donc la positivité et la stabilité.

### 1. Solution analytique en cosinus (`erreurs_analytiques.csv`)
c = cos(kπx/L) cos(mπy/L) exp(−(D(k² + m²)π²/L² + λ)t), s = 0, D = 1, λ = 2, L = 1, t = 0,02, N = 64, Δt ≈ 0,5 × limite.

| (k, m) | erreur max | erreur max relative | erreur L2 | écart au schéma exact (1 + Δt μ_h)^n |
|---|---|---|---|---|
| (1, 0) | 2,62e-06 | 3,32e-06 | 1,85e-06 | 1,9e-14 |
| (1, 2) | 4,65e-05 | 1,30e-04 | 2,33e-05 | 1,2e-14 |
| (2, 2) | 1,44e-04 | 7,30e-04 | 7,23e-05 | 3,1e-15 |
| (3, 1) | 2,14e-05 | 1,60e-04 | 1,07e-05 | 5,0e-15 |
| (0, 4) | 9,61e-05 | 2,36e-03 | 6,83e-05 | 1,6e-15 |

La dernière colonne compare la solution numérique à la solution EXACTE du schéma discret (le mode cosinus est un vecteur propre du laplacien discret de Neumann) : l'écart est au niveau de l'arrondi, ce qui vérifie le stencil, le bord et le terme λ. La solution analytique est retrouvée (erreur relative ≤ 2,4e-03).

### 2. Ordres de convergence (`convergence.csv`)

- **Espace** (D = 1, λ = 1, mode (1, 2), t = 0,02, Δt fixe = 1,53e-06, N = 8, 16, 32, 64, 128) : pente globale **2,052** (attendue 2) ; ordres locaux 1,898, 1,990, 2,058, 2,289 ; pente de la seule part spatiale 1,969. Sur la grille la plus fine, la part temporelle (1,4e-05, constante car Δt est fixe) n'est plus négligeable devant la part spatiale et de signe opposé : le dernier ordre local est gonflé pour cette raison ; la pente de la part spatiale seule est la mesure propre.
- **Temps** (N = 32, mode (2, 3), λ = 2, Δt = limite / 2^j, j = 0..6, référence = solution semi-discrète exacte, donc erreur purement temporelle) : pente **1,003** (attendue 1) ; ordres locaux 1,010, 1,005, 1,002, 1,001, 1,001, 1,000.
- **Combiné, Δt = 0,5 × limite** (Δt ∝ h² ; r = DΔt/h² = 0,125 pour N ≥ 16, mais 0,116 à N = 8 car le nombre de pas est arrondi à l'entier supérieur) : pente globale 1,715 ; ordres locaux 0,649, 1,966, 1,992, 1,989. Les ordres locaux valent environ 2 dès N = 16 : la pente globale de 1,715 vient du seul point N = 8. Explication : la part spatiale (pente 1,969) et la part temporelle (pente 1,946) sont chacune d'ordre 2 en h mais de signes opposés (le laplacien discret sous-estime la décroissance, Euler explicite la surestime). Au premier ordre, elles s'annulent pour r* = D²(k⁴ + m⁴)π⁴ / [6 (D(k² + m²)π² + λ)²] = 0,109 sur le mode (1, 2) avec λ = 1 (0,113 sans λ). Au r utilisé (0,125), le terme en h² n'est pas annulé mais réduit à environ 15 % de la part spatiale seule : l'erreur totale reste d'ordre 2, avec une petite constante. À N = 8 seulement, r = 0,116 est plus proche de r* (résidu ≈ 7 %) : la compensation y est presque complète et les termes d'ordre supérieur dominent, d'où l'ordre local de 0,649.
- **Combiné, Δt = 0,25 × limite** (r ≈ 0,0625, sans compensation ; cas AJOUTÉ après avoir constaté la compensation ci-dessus) : pente **1,989** (attendue 2) ; ordres locaux 1,973, 1,983, 1,997, 1,999.

| étude | N | Δt | erreur max | part spatiale | part temporelle |
|---|---|---|---|---|---|
| espace | 8 | 1,526e-06 | 1,429e-02 | 1,430e-02 | 1,226e-05 |
| espace | 16 | 1,526e-06 | 3,832e-03 | 3,846e-03 | 1,365e-05 |
| espace | 32 | 1,526e-06 | 9,648e-04 | 9,788e-04 | 1,401e-05 |
| espace | 64 | 1,526e-06 | 2,317e-04 | 2,458e-04 | 1,410e-05 |
| espace | 128 | 1,526e-06 | 4,739e-05 | 6,152e-05 | 1,412e-05 |
| temps | 32 | 2,440e-04 | 3,697e-03 | 2,158e-03 | 5,856e-03 |
| temps | 32 | 1,220e-04 | 7,503e-04 | 2,158e-03 | 2,909e-03 |
| temps | 32 | 6,101e-05 | 7,088e-04 | 2,158e-03 | 1,449e-03 |
| temps | 32 | 3,050e-05 | 1,435e-03 | 2,158e-03 | 7,236e-04 |
| temps | 32 | 1,525e-05 | 1,797e-03 | 2,158e-03 | 3,615e-04 |
| temps | 32 | 7,626e-06 | 1,978e-03 | 2,158e-03 | 1,807e-04 |
| temps | 32 | 3,813e-06 | 2,068e-03 | 2,158e-03 | 9,032e-05 |
| combine_0.5 | 8 | 1,818e-03 | 8,802e-04 | 1,430e-02 | 1,518e-02 |
| combine_0.5 | 16 | 4,878e-04 | 5,612e-04 | 3,846e-03 | 4,407e-03 |
| combine_0.5 | 32 | 1,220e-04 | 1,436e-04 | 9,788e-04 | 1,122e-03 |
| combine_0.5 | 64 | 3,049e-05 | 3,611e-05 | 2,458e-04 | 2,819e-04 |
| combine_0.5 | 128 | 7,628e-06 | 9,094e-06 | 6,152e-05 | 7,061e-05 |
| combine_0.25 | 8 | 9,524e-04 | 6,493e-03 | 1,430e-02 | 7,805e-03 |
| combine_0.25 | 16 | 2,439e-04 | 1,654e-03 | 3,846e-03 | 2,192e-03 |
| combine_0.25 | 32 | 6,098e-05 | 4,183e-04 | 9,788e-04 | 5,605e-04 |
| combine_0.25 | 64 | 1,526e-05 | 1,048e-04 | 2,458e-04 | 1,410e-04 |
| combine_0.25 | 128 | 3,815e-06 | 2,621e-05 | 6,152e-05 | 3,531e-05 |

Figure : `convergence.png`.

### 3. Instabilité au-delà de la limite (`instabilite.csv`, `instabilite.png`)
N = 64, D = 1, λ = 0,1, dépôt ponctuel de masse 1 au centre, 400 pas. Δt_max = 1/(4D/h² + λ) = 6,1035e-05 ; seuil de stabilité de von Neumann exact pour cette grille 2/(λ + 8D/h² cos²(π/2N)) = 1,00061 × Δt_max (un peu au-dessus : la borne imposée est suffisante et garantit en plus la positivité).

| Δt / limite | max abs final | min global | 1er pas avec c < 0 | |g| prédit (mode max) | croissance observée par pas | masse finale / attendue |
|---|---|---|---|---|---|---|
| 0,95 | 3,419e+00 | 0,000e+00 | aucun | 0,8988 | 0,9966 | 1,000000 |
| 1,00 | 6,495e+00 | -1,563e-13 | 5 | 0,9988 | 0,9966 | 1,000000 |
| 1,02 | 2,154e+07 | -2,149e+07 | 1 | 1,0388 | 1,0365 | 1,000000 |
| 1,05 | 1,227e+17 | -1,224e+17 | 1 | 1,0987 | 1,0963 | 1,370207 |
| 1,10 | 1,667e+32 | -1,663e+32 | 1 | 1,1987 | 1,1959 | 1,91e+14 |

Au-delà de la limite, le mode le plus raide (damier, (−1)^(i+j)) est amplifié d'un facteur |g| > 1 à chaque pas : max |c| explose et le champ devient négatif dès le premier pas (coefficient central < 0). La croissance observée sur la seconde moitié rejoint |g| prédit à 0,3 % près (écart systématique de 0,22 à 0,23 %, l'observation restant légèrement sous la prédiction). À Δt = limite exactement, le coefficient central est nul en arithmétique exacte ; en flottants, le minimum vaut -1,56e-13, soit 3,8e-17 × max |c0| : erreur d'arrondi, pas une perte de positivité (aucune valeur négative à 0,95 × limite). Masse : en arithmétique exacte, Σ Δ_h c = 0 quel que soit Δt, donc la masse suit (1 − λΔt)^n même au-delà de la limite (le damier est de somme nulle) ; c'est bien le cas jusqu'à 1,02 × limite (rapport 1,000000). À 1,05 et 1,10 × limite, le rapport s'écarte de 1 uniquement parce que la somme de valeurs de ±1e17 à ±1e32 perd toute précision en flottants (erreur d'arrondi ≈ 1e-16 × max |c|). Conclusion : la conservation de la masse ne détecte pas l'instabilité ; seuls la croissance de max |c| et la perte de positivité la révèlent.

### 4. Illustration SYNTHÉTIQUE d'un territoire marqué (`territoire.csv`, `territoire_synthetique.png`)
Dépôt le long d'un anneau (frontière) et à un site central, D = 0.002, λ = 0.5, N = 128, T = 10,00. Minimum global 0,00e+00 (≥ 0) ; écart relatif maximal au bilan de masse exact M(n+1) = (1 − λΔt) M(n) + Δt h² Σ s : 3,6e-16 (arrondi machine) ; masse finale 0,1532 contre masse stationnaire h² Σ s / λ = 0,1542 ; longueur de diffusion √(D/λ) = 0,063. Paramètres arbitraires : c'est une illustration du solveur, pas un modèle calibré de marquage par de vrais loups.

<!-- FIN RESULTATS AUTO -->
