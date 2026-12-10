#!/usr/bin/env bash
# Projet « Loup gris » – reproduction complète en une commande.
#
#   bash run_all.sh                 # tests + tous les scripts en --quick (vérification)
#   bash run_all.sh --full          # idem, puis tous les scripts en mode complet (long, voir README.md)
#   bash run_all.sh --no-report     # ne compile pas le rapport ni les slides
#   bash run_all.sh --help
#
# Variables d'environnement facultatives :
#   PYTHON=python3.12   interpréteur utilisé pour créer .venv (défaut : python3)
#   SKIP_INSTALL=1      ne lance pas pip install (environnement déjà prêt, machine hors ligne)
#
# Les sorties --quick vont dans results/<module>/quick/ et ne servent qu'à vérifier les scripts.
# Les sorties complètes vont dans results/<module>/ et ÉCRASENT les résultats présents.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

FULL=0
REPORT=1
for arg in "$@"; do
    case "$arg" in
        --full) FULL=1 ;;
        --no-report) REPORT=0 ;;
        -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Option inconnue : $arg (voir --help)" >&2; exit 2 ;;
    esac
done

DATA_FILE="data/Latham Alberta Wolves.csv"
VENV_PY="$ROOT/.venv/bin/python"
declare -a SUMMARY=()
FAILED=0

banner() { printf '\n==================== %s ====================\n' "$*"; }

# step "libellé" commande args... : exécute, chronomètre, note le statut sans interrompre la suite.
step() {
    local label="$1"; shift
    banner "$label"
    echo "+ $*"
    local t0=$SECONDS status
    if "$@"; then status="OK"; else status="ÉCHEC"; FAILED=1; fi
    local dt=$((SECONDS - t0))
    SUMMARY+=("$(printf '%-6s %6d s  %s' "$status" "$dt" "$label")")
}

skip() {
    SUMMARY+=("$(printf '%-6s %6s    %s' "SAUTÉ" "-" "$1 ($2)")")
    echo "[sauté] $1 : $2"
}

# ------------------------------------------------------------------ 1. environnement
banner "Environnement Python"
if [[ ! -x "$VENV_PY" ]]; then
    PY="${PYTHON:-python3}"
    echo "Création de .venv avec $PY"
    "$PY" -m venv .venv
fi
"$VENV_PY" --version
if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
    "$VENV_PY" -m pip install --quiet --disable-pip-version-check -r requirements.txt
    echo "requirements.txt installé."
else
    echo "SKIP_INSTALL=1 : installation sautée."
fi

# ------------------------------------------------------------------ 2. données réelles
banner "Données réelles"
HAVE_DATA=1
if [[ -f "$DATA_FILE" ]]; then
    echo "Trouvé : $DATA_FILE"
else
    HAVE_DATA=0
    cat <<'EOF'
ABSENT : data/Latham Alberta Wolves.csv
Ce fichier n'est pas versionné (data/ est dans .gitignore). Pour l'obtenir :
  1. Movebank Data Repository, jeu « Latham Alberta Wolves »,
     doi:10.5441/001/1.7vr1k987 (https://doi.org/10.5441/001/1.7vr1k987), licence CC0.
  2. Télécharger le CSV des relevés GPS et l'enregistrer sous :
     data/Latham Alberta Wolves.csv
     (colonnes utilisées : individual-local-identifier, timestamp, location-lat,
      location-long, gps:dop, gps:fix-type)
  3. Citer : Latham A. D. M. & Boutin S. (2019), données « Latham Alberta Wolves »,
     Movebank Data Repository, doi:10.5441/001/1.7vr1k987 ; étude : Latham et al. (2011),
     Ecological Applications 21(8):2854-2865.
Sans ce fichier : run_supervised.py et la partie HMM réel de run_control.py sont sautés,
et le test sur le fichier réel de tests/test_supervised.py est marqué « skipped ».
EOF
fi

# Données réelles ouvertes de l'application énergie (PVGIS + compteurs de Londres)
HAVE_ENERGY_DATA=1
ENERGY_PV="data/energy/pvgis/pvgis_casablanca_2011_2014_1kWp.json"
if [[ -f "$ENERGY_PV" ]] && [[ $(ls data/energy/lcl/LCL-June2015v2_*.csv.gz 2>/dev/null | wc -l) -eq 10 ]]; then
    echo "Trouvé : données énergie réelles (data/energy/pvgis, data/energy/lcl, 10 parties)"
else
    HAVE_ENERGY_DATA=0
    cat <<'EOF2'
ABSENT ou incomplet : data/energy/ (application énergie sur données réelles ouvertes)
Ces fichiers ne sont pas versionnés. Pour les obtenir (environ 4 min 30, 45 Mo) :
  .venv/bin/python scripts/fetch_energy_data.py
Sources :
  - PVGIS 5.3 (JRC, Commission européenne), estimation satellitaire, Casablanca :
    https://re.jrc.ec.europa.eu/api/v5_3/seriescalc
  - SmartMeter Energy Consumption Data in London Households (UK Power Networks,
    Low Carbon London), licence CC BY 4.0 :
    https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households
Sans ces fichiers : run_energy_real.py est sauté.
EOF2
fi

# ------------------------------------------------------------------ 3. tests
step "pytest tests/" "$VENV_PY" -m pytest -q tests/

# ------------------------------------------------------------------ 4. scripts
run_scripts() {
    local mode="$1"            # "quick" ou "complet"
    local q=()
    [[ "$mode" == "quick" ]] && q=(--quick)

    step "run_optim.py ${q[*]:-}"                "$VENV_PY" experiments/run_optim.py "${q[@]}"
    step "run_optim.py --diagnostic ${q[*]:-}"   "$VENV_PY" experiments/run_optim.py --diagnostic "${q[@]}"
    if [[ $HAVE_DATA == 1 ]]; then
        step "run_control.py ${q[*]:-}"          "$VENV_PY" experiments/run_control.py "${q[@]}"
        step "run_supervised.py ${q[*]:-}"       "$VENV_PY" experiments/run_supervised.py "${q[@]}"
    else
        step "run_control.py --part ablation ${q[*]:-}" \
                                                 "$VENV_PY" experiments/run_control.py --part ablation "${q[@]}"
        skip "run_control.py --part hmm ${q[*]:-}" "données Latham absentes"
        skip "run_supervised.py ${q[*]:-}"         "données Latham absentes"
    fi
    step "run_rl.py ${q[*]:-}"                   "$VENV_PY" experiments/run_rl.py "${q[@]}"
    step "run_pde.py ${q[*]:-}"                  "$VENV_PY" experiments/run_pde.py "${q[@]}"
    if [[ -f experiments/run_energy.py ]]; then
        step "run_energy.py ${q[*]:-}"           "$VENV_PY" experiments/run_energy.py "${q[@]}"
    else
        skip "run_energy.py ${q[*]:-}" "script absent"
    fi
    if [[ ! -f experiments/run_energy_real.py ]]; then
        skip "run_energy_real.py ${q[*]:-}" "script absent"
    elif [[ $HAVE_ENERGY_DATA == 1 ]]; then
        step "run_energy_real.py ${q[*]:-}"      "$VENV_PY" experiments/run_energy_real.py "${q[@]}"
    else
        skip "run_energy_real.py ${q[*]:-}" "données data/energy/ absentes"
    fi
}

run_scripts quick
if [[ $FULL == 1 ]]; then
    banner "MODE COMPLET : plusieurs dizaines de minutes (durées mesurées dans README.md)"
    run_scripts complet
fi

# ------------------------------------------------------------------ 5. rapport et slides
compile_tex() {             # compile_tex dossier fichier.tex : pdflatex trois fois
    local dir="$1" tex="$2"
    ( cd "$dir" \
      && pdflatex -interaction=nonstopmode -halt-on-error "$tex" >/dev/null \
      && pdflatex -interaction=nonstopmode -halt-on-error "$tex" >/dev/null \
      && pdflatex -interaction=nonstopmode -halt-on-error "$tex" >/dev/null \
      && echo "PDF : $dir/${tex%.tex}.pdf" ) \
    || { echo "Échec de compilation : voir $dir/${tex%.tex}.log"; return 1; }
}

if [[ $REPORT == 1 ]]; then
    if ! command -v pdflatex >/dev/null 2>&1; then
        skip "rapport et slides" "pdflatex introuvable"
    else
        if [[ -f report/main.tex ]]; then
            step "rapport (report/main.tex, pdflatex x3)" compile_tex report main.tex
        else
            skip "rapport" "report/main.tex absent"
        fi
        if [[ -f livrables/slides/slides.tex ]]; then
            step "slides (livrables/slides/slides.tex, pdflatex x3)" compile_tex livrables/slides slides.tex
        fi
    fi
else
    skip "rapport et slides" "option --no-report"
fi

# ------------------------------------------------------------------ 6. résumé
banner "Résumé"
printf '%s\n' "${SUMMARY[@]}"
echo "Durée totale : ${SECONDS} s"
if [[ $FAILED == 1 ]]; then
    echo "Au moins une étape a échoué." >&2
    exit 1
fi
echo "Toutes les étapes lancées ont réussi."
