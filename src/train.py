"""Training pipeline for phishing detection models.

Downloads the UCI dataset, performs hyperparameter tuning via 5-fold
cross-validation, trains both Random Forest and SVM, evaluates on a
held-out test set, and saves both models plus comparison results.
"""
from __future__ import annotations

from pathlib import Path

from model_training import (
    evaluate_model,
    load_dataset,
    load_results,
    prepare_data,
    save_model,
    save_results,
    train_random_forest,
    train_svm,
    tune_random_forest,
    tune_svm,
)


def train_and_save():
    """Full training pipeline: download, tune, train, evaluate, save."""
    # --- Data acquisition ---
    from generate_data import download_dataset

    dataset_path = download_dataset()
    X, y = load_dataset(dataset_path)

    print(f"Dataset loaded: {X.shape[0]} instances, {X.shape[1]} features")
    print(f"Label distribution: {dict(y.value_counts())}")

    # --- Data split ---
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(X, y)
    print(f"\nSplit: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # --- Hyperparameter tuning (5-fold CV on training set) ---
    print("\nTuning Random Forest (5-fold CV)...")
    rf_best_params = tune_random_forest(X_train, y_train)
    print(f"  Best params: {rf_best_params}")

    print("Tuning SVM (5-fold CV)...")
    svm_best_params = tune_svm(X_train, y_train)
    print(f"  Best params: {svm_best_params}")

    # --- Train final models on combined train+val ---
    X_trainval = pd.concat([X_train, X_val])
    y_trainval = pd.concat([y_train, y_val])

    print("\nTraining final models on train+validation data...")
    rf_model = train_random_forest(X_trainval, y_trainval, params=rf_best_params)
    svm_model = train_svm(X_trainval, y_trainval, params=svm_best_params)

    # --- Evaluate on held-out test set ---
    print("\n" + "=" * 50)
    print("Random Forest Performance (Test Set):")
    rf_metrics = evaluate_model(rf_model, X_test, y_test)
    for k, v in rf_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix: {rf_metrics['confusion_matrix']}")

    print("\nSVM Performance (Test Set):")
    svm_metrics = evaluate_model(svm_model, X_test, y_test)
    for k, v in svm_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix: {svm_metrics['confusion_matrix']}")

    # --- Save models and results ---
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)

    save_model(rf_model, models_dir / "phishing_model_rf.joblib")
    save_model(svm_model, models_dir / "phishing_model_svm.joblib")

    # Save the best model (higher F1) as the default
    best_model_name = "rf" if rf_metrics["f1_score"] >= svm_metrics["f1_score"] else "svm"
    best_model = rf_model if best_model_name == "rf" else svm_model
    save_model(best_model, models_dir / "phishing_model.joblib")

    # Save comparison results
    results = {
        "random_forest": {
            "best_params": rf_best_params,
            "metrics": rf_metrics,
        },
        "svm": {
            "best_params": svm_best_params,
            "metrics": svm_metrics,
        },
        "best_model": best_model_name,
        "dataset_size": int(X.shape[0]),
        "feature_count": int(X.shape[1]),
    }
    save_results(results, models_dir / "model_results.json")

    print(f"\n{'=' * 50}")
    print(f"Best model: {best_model_name.upper()} (F1={max(rf_metrics['f1_score'], svm_metrics['f1_score']):.4f})")
    print(f"Models saved to: {models_dir}")
    print(f"Results saved to: {models_dir / 'model_results.json'}")

    return results


if __name__ == "__main__":
    import pandas as pd

    train_and_save()