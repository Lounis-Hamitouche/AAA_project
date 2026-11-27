# Prix négatifs de l'électricité en France : analyse et détection

**Étudiants** : David OUEDRAOGO et Lounis HAMITOUCHE
**Encadrant** : Bilal SAID
**Données** : [data_generation_prices_FR.csv](https://github.com/AntoineAckermann/Electricite/blob/main/data_generation_prices_FR.csv)

## 1. Présentation du projet

Ce projet étudie les facteurs associés à l'apparition de prix négatifs sur le marché day-ahead de l'électricité en France.

**Question posée** : la veille avant midi, peut-on prédire si une heure du lendemain aura un prix day-ahead négatif ?

Il s'agit d'un problème de classification binaire fortement déséquilibré (environ 1,3 % d'heures négatives sur la période d'entraînement). L'objectif est double :
- identifier les caractéristiques temporelles et énergétiques associées à ces épisodes ;
- évaluer la capacité d'un modèle à détecter les heures concernées.

## 2. Données

Le jeu de données contient des observations horaires de janvier 2015 à fin 2026.
| Variable | Description |
|---|---|
| `price_da` | Prix day-ahead français (€/MWh), dont est dérivée la cible `target` (1 si prix < 0) |
| `fr_load_fc`, `de_load_fc` | Prévisions de consommation, France et Allemagne |
| `fr_solar_fc`, `de_solar_fc` | Prévisions de production solaire |
| `fr_wind_fc`, `de_wind_fc` | Prévisions de production éolienne |
| `fr_solar_capacity` | Capacité solaire installée en France |

Les valeurs manquantes (moins de 1 % sur `fr_solar_fc` et `fr_wind_fc`) sont imputées dans le Pipeline, après le découpage, pour éviter toute fuite d'information.

### Découpage chronologique

| Jeu | Rôle | Part d'heures négatives |
|---|---|---|
| `train` | Entraînement et choix des modèles (2015 à sept. 2025) | 1,27 % |
| `test` | Jours de test tenus à l'écart de l'EDA | 1,31 % |
| `oos` | Période postérieure à octobre 2025, évaluation finale | 5,96 % |

L'analyse exploratoire n'utilise que le jeu d'entraînement, afin qu'aucun choix ne soit fait à partir des données de test.

## 3. Méthodologie

1. Exploration et compréhension des données (`notebooks/01_eda.ipynb`).
2. Découpage chronologique train / test / hors échantillon.
3. Analyse descriptive des prix négatifs (par année, heure, mois, jour de la semaine).
4. Construction de variables :
   - calendaires (heure, mois, jour de la semaine, encodage cyclique, jours fériés) ;
   - énergétiques : charge résiduelle (consommation − solaire − éolien) en France et en Allemagne, part d'énergies renouvelables variables, facteur de charge solaire (production divisée par la capacité installée).
5. Entraînement de modèles de classification dans un Pipeline (imputation, features, modèle).
6. Comparaison des performances.
7. Évaluation finale sur une période chronologiquement distincte.

## 4. Principaux constats de l'EDA

- Le taux d'heures négatives progresse fortement : quasi nul avant 2019, 1,8 % en 2023, 4,2 % en 2024, 7,4 % en 2025.
- Elles se concentrent en milieu de journée (pic à 14 h), au printemps (avril à juin) et le week-end, surtout le dimanche.
- Les jours fériés en semaine se comportent comme des dimanches (3,7 % d'heures négatives contre 0,6 % pour un jour ouvré normal).
- Les variables les plus associées à la cible sont les parts de renouvelables variables et les charges résiduelles (corrélations d'environ 0,3 en valeur absolue au maximum).
- Le facteur de charge solaire évite que le modèle apprenne l'année plutôt que la météo.

## 5. Modélisation

il faut compléter cette partie avec ce qu'on fera! (random forest comme base?)

## 6. Évaluation

La classe positive étant très rare, l'accuracy n'est pas utilisée. Les performances sont mesurées avec :
- PR-AUC (Average Precision) ;
- précision, rappel et F1-score au seuil retenu ;
- matrice de confusion.

Les résultats sont présentés sur `test` puis sur la période hors échantillon, où le taux de prix négatifs est nettement plus élevé.


## 7. Limites

- Les résultats montrent des associations statistiques, pas des relations causales.
- La fréquence des prix négatifs évolue fortement dans le temps : le modèle fait face à un décalage de distribution entre l'entraînement et la période récente, ce qui limite sa généralisation.
- Les prévisions de production et de consommation sont utilisées comme variables explicatives. En conditions réelles, leur disponibilité avant midi la veille doit être vérifiée.
- Les résultats sont obtenus sur données historiques et ne constituent pas une prévision opérationnelle validée.
