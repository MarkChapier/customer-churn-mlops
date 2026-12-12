"""Optimisation de la Logistic Regression avec Optuna, suivie dans MLflow."""
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # graphiques enregistrés sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from preprocessing import RANDOM_STATE, get_preprocessor, get_splits

N_TRIALS = 30
X_train, X_val, _, y_train, y_val, _ = get_splits()  # le test reste intact


def objective(trial):
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = Pipeline([
            ("preprocessing", get_preprocessor(X_train)),
            # la pénalité L2 est celle par défaut de scikit-learn
            ("model", LogisticRegression(random_state=RANDOM_STATE, **params)),
        ])
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred),
            "recall": recall_score(y_val, y_pred),
            "f1_score": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }
        mlflow.log_params({**params, "penalty": "l2"})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model",
                                 serialization_format="cloudpickle")

        with tempfile.TemporaryDirectory() as tmp:
            for name, display in [
                ("roc_curve.png", RocCurveDisplay.from_predictions(y_val, y_proba)),
                ("confusion_matrix.png",
                 ConfusionMatrixDisplay.from_predictions(y_val, y_pred)),
            ]:
                path = Path(tmp) / name
                display.figure_.savefig(path, bbox_inches="tight")
                plt.close(display.figure_)
                mlflow.log_artifact(str(path))

    return metrics["f1_score"]


if __name__ == "__main__":
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Telco_Customer_Churn_Optuna")

    with mlflow.start_run(run_name="study_LogisticRegression"):
        study = optuna.create_study(
            study_name="study_LogisticRegression",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),  # reproductible
        )
        study.optimize(objective, n_trials=N_TRIALS)

        # évolution du F1-score au fil des trials
        best = 0
        for t in study.trials:
            best = max(best, t.value)
            mlflow.log_metric("f1_trial", t.value, step=t.number)
            mlflow.log_metric("f1_meilleur", best, step=t.number)

        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_f1_score", study.best_value)

    print("Meilleur trial :", study.best_trial.number)
    print("Meilleur F1 (validation) :", round(study.best_value, 4))
    print("Meilleurs hyperparamètres :", study.best_params)
