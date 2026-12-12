# Prédiction du churn client (TP MLOps)

Prédire si un client d'un opérateur téléphonique risque de partir, avec le dataset
Kaggle `blastchar/telco-customer-churn`.

## Organisation du projet

| Fichier | Rôle |
|---|---|
| `preprocessing.py` | Chargement, prétraitement et découpage communs (60/20/20 stratifié, graine 42) |
| `eda.py`, `figures/` | Analyse exploratoire |
| `optimize_logistic.py` | Optimisation Optuna de la Logistic Regression (30 trials) |
| `random_forest.py` | Optimisation Optuna du Random Forest |
| `random_forest_final.py` | Évaluation finale sur le test et enregistrement du modèle |

## Installation

```bash
git clone https://github.com/MarkChapier/customer-churn-mlops.git
cd customer-churn-mlops
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

## Configuration du serveur MLflow

Dans un premier terminal, à la racine du projet :

```bash
conda activate mlflow-env
mlflow ui
```

L'interface est disponible sur http://127.0.0.1:5000. Les scripts utilisent cette
adresse et l'expérience `Telco_Customer_Churn_Optuna`. Le serveur doit rester ouvert.

## Reproduire les résultats

Dans un second terminal, avec le même environnement :

```bash
python eda.py
python optimize_logistic.py
python random_forest.py
```

L'optimisation du Random Forest n'a pas de graine Optuna : ses résultats varient d'un
lancement à l'autre. Le modèle final utilise donc les hyperparamètres écrits ci-dessous.

## Comparaison des modèles (validation)

| Modèle | Meilleur F1 |
|---|---|
| Random Forest | **0,6366** |
| Logistic Regression | 0,6271 |

Le Random Forest est retenu car il obtient le meilleur F1-score, la métrique principale.
L'écart (0,0095) est très faible : les deux modèles ont des performances quasi équivalentes.

## Reproduire le meilleur modèle

Hyperparamètres retenus : `n_estimators=118`, `max_depth=13`, `min_samples_split=15`,
`min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced"`.

```bash
python random_forest_final.py
```

Le script réentraîne le modèle sur Train + Validation, l'évalue sur le Test (non utilisé
pendant l'optimisation) et l'enregistre dans le Model Registry sous le nom
`RandomForest_Churn_Final`.
