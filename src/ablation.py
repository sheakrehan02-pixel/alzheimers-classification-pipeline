"""
Feature-set ablation for the Alzheimer's classification pipeline.

Compares models trained on:
- all features
- cognitive / functional / symptom features only
- demographic, lifestyle, history, and lab features only

This check is included so reported performance can be interpreted honestly.
"""

import os
from typing import Dict, List

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from train import create_logistic_regression, create_random_forest
from validate_schema import COGNITIVE_FEATURES, RISK_FEATURES


def _available(columns: List[str], feature_names: List[str]) -> List[str]:
    return [col for col in columns if col in feature_names]


def _score_model(model, X_test, y_test) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def run_ablation(X_train: pd.DataFrame,
                 y_train: pd.Series,
                 X_test: pd.DataFrame,
                 y_test: pd.Series,
                 feature_names: List[str],
                 random_state: int = 42,
                 results_dir: str = "results") -> pd.DataFrame:
    """Train the same model types on three feature sets and export metrics."""
    feature_sets = {
        "all_features": list(feature_names),
        "cognitive_only": _available(COGNITIVE_FEATURES, feature_names),
        "risk_labs_lifestyle_only": _available(RISK_FEATURES, feature_names),
    }

    rows = []
    print("\n" + "=" * 60)
    print("FEATURE-SET ABLATION")
    print("=" * 60)
    print("This compares whether performance comes from cognitive scores")
    print("or from demographic, lifestyle, history, and lab features.\n")

    for set_name, cols in feature_sets.items():
        if not cols:
            print(f"Skipping {set_name}: no matching columns")
            continue

        rf = create_random_forest(random_state=random_state)
        lr = create_logistic_regression(random_state=random_state)
        rf.fit(X_train[cols], y_train)
        lr.fit(X_train[cols], y_train)

        rf_metrics = _score_model(rf, X_test[cols], y_test)
        lr_metrics = _score_model(lr, X_test[cols], y_test)

        print(
            f"{set_name:<28} n={len(cols):2d}  "
            f"RF AUC={rf_metrics['roc_auc']:.3f} acc={rf_metrics['accuracy']:.3f}  "
            f"LR AUC={lr_metrics['roc_auc']:.3f} acc={lr_metrics['accuracy']:.3f}"
        )

        rows.append({
            "feature_set": set_name,
            "n_features": len(cols),
            "random_forest_accuracy": rf_metrics["accuracy"],
            "random_forest_roc_auc": rf_metrics["roc_auc"],
            "logistic_regression_accuracy": lr_metrics["accuracy"],
            "logistic_regression_roc_auc": lr_metrics["roc_auc"],
        })

    results = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "ablation_metrics.csv")
    results.to_csv(out_path, index=False)
    print(f"\nAblation metrics saved to: {out_path}")
    return results
