"""
Alzheimer's Classification ML Pipeline

Work-in-progress student project. Trains and evaluates binary classifiers
on a public synthetic Alzheimer's dataset. Not for clinical use.
"""

import os
import sys
import argparse

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(project_root, "src"))
sys.path.append(project_root)

from validate_schema import load_and_validate, SchemaValidationError
from src.eda import perform_eda
from src.preprocess import prepare_data
from src.train import train_all_models
from src.evaluate import compare_models
from src.explain import explain_models
from src.ablation import run_ablation

CLASS_NAMES = ["No Alzheimer's", "Alzheimer's"]


def main(args):
    """Execute the classification pipeline."""
    print("\n" + "=" * 70)
    print("ALZHEIMER'S CLASSIFICATION ML PIPELINE")
    print("Work in progress — synthetic public dataset — not for clinical use")
    print("=" * 70)

    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("\n" + "=" * 70)
    print("STEP 1: DATA LOADING AND SCHEMA VALIDATION")
    print("=" * 70)

    data_path = args.data_path

    if not os.path.exists(data_path):
        print(f"\nData file not found: {data_path}")
        print("Expected file: data/alzheimers_disease_data_adapted.csv")
        print("See YOUR_DATA_GUIDE.md for how to prepare the Kaggle CSV.")
        return

    try:
        print(f"Loading and validating data from: {data_path}")
        df = load_and_validate(data_path, strict=True, check_ranges=args.check_ranges)
        print("Schema validation passed")
    except SchemaValidationError as e:
        print("\nSchema validation failed:")
        print(str(e))
        print("\nPlease ensure your data matches data/placeholder_schema.csv.")
        return
    except Exception as e:
        print(f"\nError loading data: {e}")
        return

    print(f"Dataset shape: {df.shape}")
    if "diagnosis" in df.columns:
        print(f"Class distribution:\n{df['diagnosis'].value_counts().sort_index()}")

    if not args.skip_eda:
        print("\n" + "=" * 70)
        print("STEP 2: EXPLORATORY DATA ANALYSIS")
        print("=" * 70)
        perform_eda(df, target_col="diagnosis", results_dir="results")
    else:
        print("\nSkipping EDA (--skip-eda flag set)")

    print("\n" + "=" * 70)
    print("STEP 3: DATA PREPROCESSING")
    print("=" * 70)

    try:
        preprocessed = prepare_data(
            df,
            target_col="diagnosis",
            test_size=args.test_size,
            val_size=args.val_size,
            random_state=args.seed,
            imputation_strategy=args.imputation_strategy,
        )

        print(f"Training set: {preprocessed['X_train'].shape}")
        if preprocessed["X_val"] is not None:
            print(f"Validation set: {preprocessed['X_val'].shape}")
        print(f"Test set: {preprocessed['X_test'].shape}")
        print(f"Features: {len(preprocessed['feature_names'])}")
        print(f"Class distribution: {preprocessed['class_distribution']}")
    except Exception as e:
        print(f"\nPreprocessing failed: {e}")
        return

    if not args.skip_training:
        print("\n" + "=" * 70)
        print("STEP 4: MODEL TRAINING")
        print("=" * 70)

        try:
            models = train_all_models(
                preprocessed["X_train"],
                preprocessed["y_train"],
                X_val=preprocessed["X_val"],
                y_val=preprocessed["y_val"],
                models_dir="models",
                random_state=args.seed,
                include_xgboost=args.include_xgboost,
                include_baseline=True,
            )
            print(f"\nTrained {len(models)} model(s)")
        except Exception as e:
            print(f"\nTraining failed: {e}")
            return
    else:
        print("\nSkipping training (--skip-training flag set)")
        models = {}

    metrics = {}
    if not args.skip_evaluation and models:
        print("\n" + "=" * 70)
        print("STEP 5: MODEL EVALUATION")
        print("=" * 70)

        try:
            metrics = compare_models(
                models,
                preprocessed["X_test"],
                preprocessed["y_test"],
                results_dir="results",
                class_names=CLASS_NAMES,
                perform_cv=args.perform_cv or args.research,
                X_train=preprocessed["X_train"],
                y_train=preprocessed["y_train"],
                bootstrap_ci=args.research,
                n_bootstrap=1000,
                export_csv=os.path.join("results", "research_metrics.csv"),
            )
        except Exception as e:
            print(f"\nEvaluation failed: {e}")
            metrics = {}
    else:
        if not models:
            print("\nSkipping evaluation (no models trained)")
        else:
            print("\nSkipping evaluation (--skip-evaluation flag set)")

    if args.research and models:
        print("\n" + "=" * 70)
        print("STEP 5b: FEATURE-SET ABLATION")
        print("=" * 70)
        try:
            run_ablation(
                preprocessed["X_train"],
                preprocessed["y_train"],
                preprocessed["X_test"],
                preprocessed["y_test"],
                preprocessed["feature_names"],
                random_state=args.seed,
                results_dir="results",
            )
        except Exception as e:
            print(f"\nAblation had issues: {e}")

    if not args.skip_explain and models:
        print("\n" + "=" * 70)
        print("STEP 6: MODEL EXPLAINABILITY")
        print("=" * 70)

        try:
            explain_models(
                models,
                preprocessed["X_test"],
                preprocessed["feature_names"],
                results_dir="results",
            )
        except Exception as e:
            print(f"\nExplainability analysis had issues: {e}")
    else:
        if not models:
            print("\nSkipping explainability (no models trained)")
        else:
            print("\nSkipping explainability (--skip-explain flag set)")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print("\nResults Summary:")
    print(f"  - Data file: {data_path}")
    print("  - Models saved to: models/")
    print("  - Results/plots saved to: results/")

    if metrics:
        print("\nBest Model Performance:")
        best_model = max(
            metrics.items(),
            key=lambda x: x[1].get("roc_auc", 0) if "roc_auc" in x[1] else 0,
        )
        print(f"  - Model: {best_model[0]}")
        if "roc_auc" in best_model[1]:
            print(f"  - ROC-AUC: {best_model[1]['roc_auc']:.4f}")
        print(f"  - Accuracy: {best_model[1]['accuracy']:.4f}")
        print(f"  - F1-Score: {best_model[1]['f1']:.4f}")

    print("\nIMPORTANT:")
    print("  This is a work-in-progress student project on a synthetic dataset.")
    print("  Results describe this file only and are not for clinical use.")
    print("  Check results/ablation_metrics.csv before interpreting accuracy.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Alzheimer's Classification ML Pipeline (work in progress)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python main.py --data-path data/alzheimers_disease_data_adapted.csv
  python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
        """,
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="data/alzheimers_disease_data_adapted.csv",
        help="Path to classification CSV (default: data/alzheimers_disease_data_adapted.csv)",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split (default: 0.2)")
    parser.add_argument("--val-size", type=float, default=0.1, help="Validation split of remaining data (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--imputation-strategy",
        type=str,
        default="mean",
        choices=["mean", "median", "knn"],
        help="Missing value imputation strategy (default: mean)",
    )
    parser.add_argument("--check-ranges", action="store_true", help="Validate value ranges during schema validation")
    parser.add_argument("--skip-eda", action="store_true", help="Skip exploratory data analysis")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    parser.add_argument("--skip-evaluation", action="store_true", help="Skip model evaluation")
    parser.add_argument("--skip-explain", action="store_true", help="Skip explainability analysis")
    parser.add_argument("--include-xgboost", action="store_true", help="Include XGBoost if installed")
    parser.add_argument("--perform-cv", action="store_true", help="Perform cross-validation during evaluation")
    parser.add_argument(
        "--research",
        action="store_true",
        help="Add 5-fold CV, bootstrap 95%% CI, and feature-set ablation",
    )

    args = parser.parse_args()
    main(args)
