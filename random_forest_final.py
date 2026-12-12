
# ============================================================
# TP MLOps - RANDOM FOREST FINAL
# Entrainement sur Train + Validation
# Evaluation sur Test et enregistrement MLflow
# ============================================================

import os
import tempfile

import pandas as pd
import mlflow
import mlflow.sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    classification_report
)

from preprocessing import get_splits, get_preprocessor

# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_registry_uri("http://127.0.0.1:5000")

mlflow.set_experiment("Telco_Customer_Churn_Optuna")

# Meilleurs hyperparametres trouves avec Optuna
BEST_PARAMS = {
    "n_estimators": 118,
    "max_depth": 13,
    "min_samples_split": 15,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced"
}

# ============================================================
# CHARGEMENT DES DONNEES
# ============================================================

print("Chargement des donnees...")

X_train, X_val, X_test, y_train, y_val, y_test = get_splits()

print("Train :", len(X_train))
print("Validation :", len(X_val))
print("Test :", len(X_test))

# Regroupement de Train et Validation
X_trainval = pd.concat([X_train, X_val])
y_trainval = pd.concat([y_train, y_val])

print("\nEntrainement sur Train + Validation...")
print("Nombre de donnees :", len(X_trainval))

# ============================================================
# CREATION DU MODELE FINAL
# ============================================================

model = Pipeline([
    ("preprocessor", get_preprocessor(X_trainval)),
    ("classifier", RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **BEST_PARAMS
    ))
])

# Entrainement du modele final
model.fit(X_trainval, y_trainval)

print("\nEntrainement termine.")

# ============================================================
# EVALUATION FINALE SUR LE JEU TEST
# ============================================================

print("\nEvaluation finale sur le jeu Test...")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_proba)

print("\n===================================")
print("RESULTATS FINAUX - RANDOM FOREST")
print("===================================")

print("Accuracy :", accuracy)
print("Precision :", precision)
print("Recall :", recall)
print("F1-score :", f1)
print("ROC-AUC :", auc)

print("\nRapport de classification :")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"],
    zero_division=0
))

# ============================================================
# ENREGISTREMENT DANS MLFLOW
# ============================================================

print("\nEnregistrement du modele final dans MLflow...")

with mlflow.start_run(run_name="RandomForest_Final_Model"):

    mlflow.log_params(BEST_PARAMS)

    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1_score": f1,
        "test_roc_auc": auc
    })

    mlflow.log_param("training_data", "Train + Validation")
    mlflow.log_param("evaluation_data", "Test")
    mlflow.log_param("model_type", "RandomForestClassifier")

    with tempfile.TemporaryDirectory() as temp_dir:

        # Matrice de confusion
        cm = confusion_matrix(y_test, y_pred)

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No Churn", "Churn"]
        )

        disp.plot(cmap="Blues")
        plt.title("Random Forest - Final Confusion Matrix")

        cm_path = os.path.join(
            temp_dir, "final_confusion_matrix.png"
        )

        plt.savefig(cm_path, bbox_inches="tight")
        plt.close()

        mlflow.log_artifact(cm_path)

        # Courbe ROC
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Random Forest - Final ROC Curve")
        plt.legend()

        roc_path = os.path.join(
            temp_dir, "final_roc_curve.png"
        )

        plt.savefig(roc_path, bbox_inches="tight")
        plt.close()

        mlflow.log_artifact(roc_path)

    # Enregistrement et inscription au Model Registry
    mlflow.sklearn.log_model(
        sk_model=model,
        name="random_forest_final",
        registered_model_name="RandomForest_Churn_Final",
        serialization_format="cloudpickle"
    )

print("\n===================================")
print("MODELE FINAL ENREGISTRE")
print("===================================")
print("Nom dans le Model Registry : RandomForest_Churn_Final")
print("Evaluation finale terminee.")
