# AAA_project
Students: David OUEDRAOGO and Lounis HAMITOUCHE

Professor: Bilal SAID

Link of the dataset: https://github.com/AntoineAckermann/Electricite/blob/main/data_generation_prices_FR.csv

# Analyse des facteurs associés aux prix négatifs de l'électricité en France

## 1. Présentation du projet

Ce projet étudie les facteurs associés à l'apparition de prix négatifs sur le marché day-ahead de l'électricité en France.

L'objectif est d'identifier les caractéristiques temporelles et énergétiques liées à ces épisodes, puis d'évaluer la capacité d'un modèle de classification à détecter les heures présentant un prix négatif.

## 2. Données

Le jeu de données contient des observations horaires couvrant la période 2015–2026.

Les variables comprennent notamment :
- Le prix day-ahead français.
- Les prévisions de consommation électrique en France et en Allemagne.
- Les prévisions de production solaire et éolienne en France et en Allemagne.
- La capacité solaire installée en France.
- Des variables temporelles.

## 3. Méthodologie

Le projet suit plusieurs étapes :

1. Exploration et compréhension des données.
2. Nettoyage et préparation des données.
3. Analyse descriptive des prix négatifs.
4. Création de variables temporelles.
5. Entraînement de modèles de classification.
6. Comparaison des performances.
7. Évaluation finale sur une période chronologiquement distincte.

## 4. Modélisation

Un modèle Random Forest est utilisé pour distinguer les heures avec prix négatif des autres heures.

Deux configurations sont comparées :
- Variables calendaires uniquement.
- Variables calendaires et énergétiques.

## 5. Évaluation

Les performances sont étudiées à l'aide de plusieurs indicateurs :
- Average Precision.
- ROC AUC.
- Précision.
- Rappel.
- F1-score.
- Matrice de confusion.

## 6. Limites

Les résultats mettent en évidence des associations statistiques et ne démontrent pas de relations causales.

La fréquence des prix négatifs évolue fortement au cours du temps. Cette évolution constitue une difficulté importante pour la généralisation du modèle.

Les résultats ne doivent pas être interprétés comme une prévision opérationnelle émise la veille du marché.
