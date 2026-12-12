
# ============================================================
# TP MLOps - RANDOM FOREST
# Optimisation Optuna et suivi MLflow
# ============================================================

import os
import tempfile

import optuna
import mlflow
import mlflow.sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score
)

from preprocessing import get_splits, get_preprocessor

RANDOM_STATE = 42
N_TRIALS = 30

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

# ============================================================
# CHARGEMENT DES DONNEES
# ============================================================

print("Chargement des donnees...")

X_train, X_val, X_test, y_train, y_val, y_test = get_splits()

print("Train :", len(X_train))
print("Validation :", len(X_val))
print("Test :", len(X_test))


# ============================================================
# FONCTION D'OPTIMISATION
# ============================================================

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2"]
        ),
        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced"]
        )
    }

    model = Pipeline([
        ("preprocessor", get_preprocessor(X_train)),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params
        ))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    auc = roc_auc_score(y_val, y_proba)

    # ========================================================
    # RUN ENFANT MLFLOW POUR CHAQUE ESSAI
    # ========================================================

    with mlflow.start_run(
        run_name=f"RandomForest_Trial_{trial.number + 1}",
        nested=True
    ):

        mlflow.log_params(params)

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": auc
        })

        with tempfile.TemporaryDirectory() as temp_dir:

            # Matrice de confusion
            cm = confusion_matrix(y_val, y_pred)

            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["No Churn", "Churn"]
            )

            disp.plot(cmap="Blues")
            plt.title("Random Forest - Confusion Matrix")

            cm_path = os.path.join(
                temp_dir, "confusion_matrix.png"
            )

            plt.savefig(cm_path, bbox_inches="tight")
            plt.close()

            mlflow.log_artifact(cm_path)

            # Courbe ROC
            fpr, tpr, _ = roc_curve(y_val, y_proba)

            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle="--")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("Random Forest - ROC Curve")
            plt.legend()

            roc_path = os.path.join(temp_dir, "roc_curve.png")

            plt.savefig(roc_path, bbox_inches="tight")
            plt.close()

            mlflow.log_artifact(roc_path)

        # Enregistrement du modele avec cloudpickle
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            serialization_format="cloudpickle"
        )

    print(
        f"Essai {trial.number + 1}/{N_TRIALS} "
        f"- F1-score : {f1:.4f}"
    )

    return f1


# ============================================================
# OPTIMISATION OPTUNA
# ============================================================

print("\nDebut de l'optimisation Optuna...")

with mlflow.start_run(run_name="RandomForest_Optuna_Optimization"):

    study = optuna.create_study(direction="maximize")

    study.optimize(objective, n_trials=N_TRIALS)

    mlflow.log_metric("best_f1_score", study.best_value)

    mlflow.log_params({
        "best_" + key: value
        for key, value in study.best_params.items()
    })

    print("\n===================================")
    print("OPTIMISATION TERMINEE")
    print("===================================")

    print("Meilleur F1-score :", study.best_value)
    print("Meilleurs hyperparametres :")

    for key, value in study.best_params.items():
        print(key, ":", value)

    # ========================================================
    # HISTORIQUE DE L'OPTIMISATION
    # ========================================================

    with tempfile.TemporaryDirectory() as temp_dir:

        ax = optuna.visualization.matplotlib.plot_optimization_history(
            study
        )

        history_path = os.path.join(
            temp_dir, "optuna_optimization_history.png"
        )

        ax.figure.savefig(history_path, bbox_inches="tight")
        plt.close(ax.figure)

        mlflow.log_artifact(history_path)


print("\nResultats enregistres dans MLflow.")
