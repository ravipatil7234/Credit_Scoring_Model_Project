"""
Credit Scoring Model
Expected target column: credit_risk
Accepted target values: good/bad (also 1/0)

Run:
    python train_model.py

Place credit_data.csv in this folder before running.
The included sample_credit_data.csv is synthetic demo data only.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "credit_data.csv"
MODEL_FILE = ROOT / "credit_scoring_model.joblib"
METRICS_FILE = ROOT / "model_metrics.json"
TARGET = "credit_risk"
RANDOM_STATE = 42


def load_data():
    # Use the user's real dataset when available; otherwise use the clearly labelled demo file.
    path = DATA_FILE if DATA_FILE.exists() else ROOT / "sample_credit_data.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Could not find credit_data.csv or sample_credit_data.csv. "
            "Put your dataset in this folder and name it credit_data.csv."
        )
    print(f"Loading: {path.name}")
    data = pd.read_csv(path)

    if TARGET not in data.columns:
        raise ValueError(
            f"Target column '{TARGET}' was not found. "
            f"Available columns: {list(data.columns)}. "
            f"Rename your target column to '{TARGET}' or edit TARGET in this file."
        )

    data = data.dropna(subset=[TARGET]).copy()
    return data


def encode_target(y):
    # Standardize common labels to 0 = bad and 1 = good.
    if pd.api.types.is_numeric_dtype(y):
        unique = set(pd.Series(y).dropna().unique())
        if unique.issubset({0, 1}):
            return y.astype(int), {0: "bad", 1: "good"}
    normalized = y.astype(str).str.strip().str.lower()
    mapping = {
        "bad": 0, "poor": 0, "default": 0, "high risk": 0, "1": 0,
        "good": 1, "low risk": 1, "non-default": 1, "non default": 1, "0": 1
    }
    unknown = sorted(set(normalized) - set(mapping))
    if unknown:
        raise ValueError(
            "Unrecognized target labels: " + ", ".join(unknown) +
            ". Use 'good'/'bad' labels, or numeric 0/1."
        )
    return normalized.map(mapping).astype(int), {0: "bad", 1: "good"}


def make_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


def main():
    data = load_data()
    y, label_names = encode_target(data[TARGET])
    X = data.drop(columns=[TARGET])

    if y.nunique() != 2:
        raise ValueError("This example expects a binary target: good or bad.")
    if len(data) < 30:
        raise ValueError("Please use at least 30 rows. More real data is strongly recommended.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    best_name = None
    best_cv_auc = -1
    best_pipeline = None

    print("\nCross-validation model comparison (training data):")
    for name, estimator in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", make_preprocessor(X_train)),
            ("classifier", estimator)
        ])
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc"
        )
        mean_auc = float(scores.mean())
        results[name] = {"cross_validation_roc_auc_mean": mean_auc}
        print(f"{name}: mean ROC-AUC = {mean_auc:.3f}")

        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_name = name
            best_pipeline = pipeline

    best_pipeline.fit(X_train, y_train)
    predictions = best_pipeline.predict(X_test)
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "selected_model": best_name,
        "selection_metric": "5-fold cross-validation ROC-AUC on training data",
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "test_f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix_labels": ["bad (0)", "good (1)"],
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "cross_validation_results": results,
        "target_encoding": {"0": "bad", "1": "good"},
        "feature_columns": list(X.columns)
    }

    joblib.dump(best_pipeline, MODEL_FILE)
    METRICS_FILE.write_text(json.dumps(metrics, indent=4), encoding="utf-8")

    print("\nSelected model:", best_name)
    print("\nTest-set metrics:")
    for key in ["test_accuracy", "test_precision", "test_recall", "test_f1_score", "test_roc_auc"]:
        print(f"{key}: {metrics[key]:.3f}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(np.array(metrics["confusion_matrix"]))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["bad", "good"], zero_division=0))
    print(f"\nSaved model to: {MODEL_FILE.name}")
    print(f"Saved metrics to: {METRICS_FILE.name}")
    print("\nImportant: this is an educational model, not a validated lending decision system.")


if __name__ == "__main__":
    main()
