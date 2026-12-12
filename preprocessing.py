"""Préparation des données, commune aux deux modèles du binôme."""
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data():
    # télécharge le dataset la première fois, puis réutilise la copie locale
    folder = kagglehub.dataset_download("blastchar/telco-customer-churn")
    df = pd.read_csv(Path(folder) / CSV_NAME)
    df = df.drop(columns=["customerID"])  # identifiant, inutile pour prédire
    # TotalCharges est lu comme du texte : les cases vides deviennent NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})  # encodage de la cible
    return df


def get_splits():
    """Découpage stratifié : 60 % train, 20 % validation, 20 % test."""
    df = load_data()
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25,  # 25 % de 80 % = 20 %
        stratify=y_trainval, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_preprocessor(X):
    """Prétraitement non entraîné, à placer dans un Pipeline avec le modèle."""
    cat_cols = [c for c in X.columns if c not in NUM_COLS]
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # valeurs manquantes
        ("scaler", StandardScaler()),                   # normalisation
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", drop="if_binary")
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("cat", categorical, cat_cols),
    ])


if __name__ == "__main__":
    df = load_data()
    print("Dimensions :", df.shape)
    print("\nTypes :\n", df.dtypes)
    print("\nValeurs manquantes :\n", df.isna().sum()[lambda s: s > 0])
    print("\nRépartition de Churn :\n", df["Churn"].value_counts(normalize=True))
    print("\nStatistiques :\n", df[NUM_COLS].describe())

    X_train, X_val, X_test, *_ = get_splits()
    print("\nTrain / Val / Test :", len(X_train), len(X_val), len(X_test))
