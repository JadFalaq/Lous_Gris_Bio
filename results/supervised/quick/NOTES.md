# Module supervisé, mode --quick (contrôle de bon fonctionnement)

Ce dossier contient la sortie de `experiments/run_supervised.py --quick`. Ce mode réduit le budget GWO
à 3 000 évaluations, le bootstrap à 200 rééchantillons et la décomposition biais-variance à B = 4. Le
reste du protocole est identique au mode complet : mêmes données, mêmes découpages et mêmes
hyperparamètres.

**Ces chiffres ne servent pas de résultats.** Les résultats à citer sont ceux du mode complet, dans
`results/supervised/` et `results/supervised/NOTES.md`.

Données réelles : Movebank « Latham Alberta Wolves », doi:10.5441/001/1.7vr1k987 (CC0).
