# Attribution des données – DONNÉES RÉELLES OUVERTES (PVGIS, LCL) + HYPOTHÈSES

Fichier écrit par `experiments/run_energy_real.py` (fonction `write_attribution`). Les fichiers de ce
dossier (et de `quick/`) contiennent des données DÉRIVÉES de deux sources ouvertes, listées ci-dessous.

## 1. Consommation : « SmartMeter Energy Consumption Data in London Households »
- Producteur : UK Power Networks (projet Low Carbon London) ; diffusion : London Datastore.
- Adresse : https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households
- Licence : Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- Sous-ensemble utilisé : parties `LCL-June2015v2_0` à `_9` de l'archive « Partitioned LCL Data.zip »
  (274 foyers, tarif « Std », 2011-2014, kWh par demi-heure, horodatages GMT/UTC).
- Modifications apportées (par ce dépôt, pas par UK Power Networks) :
  - nettoyage : relevés hors grille de 30 min et valeurs « Null » écartés, doublons retirés ;
  - conversion d'unités : somme des deux kWh demi-horaires d'une heure = kW moyen horaire ;
  - conversion de fuseau : UTC vers Europe/London ; journées locales de 24 h complètes seulement
    (jours de changement d'heure exclus) ;
  - agrégation : somme de 100 foyers tirés au hasard (graine fixée) pour chaque journée ;
  - les journées ainsi construites sont associées à du solaire de Casablanca : c'est un quartier
    SIMULÉ, pas un quartier réel.
- Fichiers contenant des données dérivées de cette source :
  - `scenarios_profils.csv` : charge horaire (kW) des 30 quartiers simulés ;
  - `scenarios.csv` : identifiants LCL des foyers tirés (colonne `foyers`), énergies journalières
    agrégées, surplus, charge maximale ;
  - `solutions.csv`, `runs_par_scenario.csv`, `references.csv`, `sensibilite_*.csv`, `ecarts_*.csv`,
    `famille_principale.csv`, `tests_exploratoires.csv`, `biais_origine.csv`, `non_realisables.csv` :
    résultats calculés sur ces profils (puissances de batterie, coûts, écarts) ;
  - `profils_ete_hiver.png` (courbes de charge), `ecarts_boites.png`, `biais_origine.png` ;
  - les fichiers correspondants de `quick/`.

## 2. Solaire : PVGIS 5.3 (Commission européenne, Joint Research Centre)
- Source : Photovoltaic Geographic Information System (PVGIS) of the European Commission Joint Research Centre,
  https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en
- Adresse de l'outil : https://re.jrc.ec.europa.eu/api/v5_3/seriescalc (Casablanca 33,5883 N ; 7,6114 W,
  PVGIS-SARAH3, 2011-2014, 1 kWc, c-Si, pose libre, angles optimaux 32° / azimut 3°, pertes 14 %).
  ESTIMATIONS SATELLITAIRES, pas des mesures.
- Conditions d'utilisation (vérifiées sur la page officielle du JRC,
  https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/general-information/usage-conditions-data-protection_en) :
  « The information provided by PVGIS is free and there are no restrictions on its use » ; il est demandé
  de citer la source. Mention : « Data and calculations based on PVGIS – © European Union, Joint Research
  Centre ». La Commission n'est pas responsable de l'usage fait de ces données et ne cautionne pas ce travail.
- Modifications apportées : W pour 1 kWc convertis en kW par kWc ; valeur horaire rangée à l'heure UTC
  de début (HYPOTHÈSE) ; conversion UTC vers Africa/Casablanca (base IANA) ; journées locales de 24 h
  seulement ; mise à l'échelle linéaire à 120 kWc.
- Fichiers contenant des données dérivées : `scenarios_profils.csv` (PV horaire, kW), `scenarios.csv`
  (production et surplus journaliers), `profils_ete_hiver.png`, et tous les résultats calculés sur ces
  profils (liste ci-dessus), y compris `quick/`.

Les données brutes ne sont pas versionnées (`data/` est exclu) ; `scripts/fetch_energy_data.py` les
retélécharge et affiche leurs sha256.
