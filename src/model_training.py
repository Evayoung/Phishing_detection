"""Model training, evaluation, and persistence for phishing detection.

Supports Random Forest and SVM classifiers with:
- 5-fold cross-validation for hyperparameter tuning
- 70/15/15 train/validation/test split with stratification
- Comprehensive evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.svm import SVC


RANDOM_STATE = 42


def load_dataset(dataset_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load the phishing dataset and split into features and labels."""
    if dataset_path is None:
        dataset_path = Path(__file__).parent.parent / "data" / "phishing_dataset.csv"
    df = pd.read_csv(dataset_path)

    # Identify the label column
    label_col = None
    for candidate in ["Result", "class", "Class", "label", "Label"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[-1]

    X = df.drop(columns=[label_col])
    y = df[label_col]
    return X, y


def prepare_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split data into 70% train, 15% validation, 15% test with stratification."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Hyperparameter tuning for Random Forest using 5-fold cross-validation."""
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_params_


def tune_svm(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Hyperparameter tuning for SVM using 5-fold cross-validation."""
    param_grid = {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    }
    grid_search = GridSearchCV(
        SVC(random_state=RANDOM_STATE),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_params_


def train_random_forest(
    X: pd.DataFrame, y: pd.Series, params: dict | None = None
) -> RandomForestClassifier:
    """Train a Random Forest classifier with optional tuned parameters."""
    default_params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": RANDOM_STATE,
    }
    if params:
        default_params.update(params)
    model = RandomForestClassifier(**default_params)
    model.fit(X, y)
    return model


def train_svm(X: pd.DataFrame, y: pd.Series, params: dict | None = None) -> SVC:
    """Train an SVM classifier with optional tuned parameters."""
    default_params = {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "random_state": RANDOM_STATE,
    }
    if params:
        default_params.update(params)
    model = SVC(**default_params)
    model.fit(X, y)
    return model


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate a model on test data and return comprehensive metrics."""
    y_pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
    """Run k-fold cross-validation and return mean/std accuracy."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return {"mean_accuracy": float(scores.mean()), "std_accuracy": float(scores.std())}


def save_model(model, path: Path | str, feature_names: list[str] | None = None):
    """Save a trained model (and optionally feature names) to disk."""
    if feature_names:
        joblib.dump({"model": model, "feature_names": feature_names}, path)
    else:
        joblib.dump(model, path)


def load_model(path: Path | str):
    """Load a model from disk. Returns (model, feature_names) or (model, None)."""
    data = joblib.load(path)
    if isinstance(data, dict):
        return data["model"], data.get("feature_names")
    return data, None


def save_results(results: dict, path: Path | str):
    """Save evaluation results as JSON."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def load_results(path: Path | str) -> dict:
    """Load evaluation results from JSON."""
    with open(path) as f:
        return json.load(f)