"""
Model Evaluation Module

Computes evaluation metrics, ROC curves, confusion matrices, and
cross-validation results for the Alzheimer's classification pipeline.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from typing import Dict, Optional, List
import pandas as pd


def compute_metrics(y_true, y_pred, y_pred_proba=None) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_pred_proba : array-like, optional
        Predicted probabilities (for ROC-AUC)
    
    Returns:
    --------
    dict
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_pred_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            metrics['roc_auc'] = np.nan
    
    return metrics


def bootstrap_confidence_interval(y_true, y_pred_proba, metric_fn, n_bootstrap: int = 1000,
                                  ci: float = 0.95, random_state: int = 42) -> Dict[str, float]:
    """
    Compute bootstrap 95% CI for a metric (e.g. ROC-AUC).
    """
    np.random.seed(random_state)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        try:
            s = metric_fn(y_true.iloc[idx] if hasattr(y_true, 'iloc') else y_true[idx],
                          y_pred_proba[idx])
            scores.append(s)
        except (ValueError, RuntimeError):
            pass
    scores = np.array(scores)
    alpha = (1 - ci) / 2
    return {
        'mean': np.mean(scores),
        'ci_lower': np.percentile(scores, alpha * 100),
        'ci_upper': np.percentile(scores, (1 - alpha) * 100),
        'std': np.std(scores)
    }


def cross_validate_model(model, X, y, cv_folds: int = 5, 
                        scoring: str = 'roc_auc',
                        random_state: int = 42) -> Dict[str, float]:
    """
    Perform cross-validation on a model.
    
    Parameters:
    -----------
    model : BaseEstimator
        Model to evaluate
    X : array-like
        Features
    y : array-like
        Labels
    cv_folds : int
        Number of cross-validation folds
    scoring : str
        Scoring metric
    random_state : int
        Random seed
    
    Returns:
    --------
    dict
        Dictionary with cross-validation statistics
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    try:
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    except (PermissionError, OSError):
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=1)
    
    return {
        'mean': np.mean(scores),
        'std': np.std(scores),
        'scores': scores.tolist(),
        'cv_folds': cv_folds
    }


def plot_roc_curve(y_true, y_pred_proba, model_name: str, save_path: Optional[str] = None):
    """
    Plot ROC curve.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Predicted probabilities
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {model_name}\n(Synthetic Alzheimer\'s Classification)', 
              fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to: {save_path}")
    
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name: str, 
                         class_names: list = None,
                         save_path: Optional[str] = None):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    model_name : str
        Name of the model
    class_names : list, optional
        Names of classes (default: ["No Alzheimer's", "Alzheimer's"])
    save_path : str, optional
        Path to save the plot
    """
    if class_names is None:
        class_names = ["No Alzheimer's", "Alzheimer's"]
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix - {model_name}\n(Synthetic Alzheimer\'s Classification)', 
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    
    plt.close()


def evaluate_model(model, X_test, y_test, model_name: str, 
                  results_dir: str = 'results',
                  class_names: list = None,
                  perform_cv: bool = False,
                  X_train=None, y_train=None,
                  bootstrap_ci: bool = False,
                  n_bootstrap: int = 1000) -> Dict[str, float]:
    """
    Comprehensive model evaluation.
    
    Parameters:
    -----------
    model : BaseEstimator
        Trained model
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test labels
    model_name : str
        Name of the model
    results_dir : str
        Directory to save results
    class_names : list, optional
        Names of classes
    perform_cv : bool
        Whether to perform cross-validation
    X_train : pd.DataFrame, optional
        Training features (for CV)
    y_train : pd.Series, optional
        Training labels (for CV)
    
    Returns:
    --------
    dict
        Evaluation metrics
    """
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"{'='*60}")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred_proba = None
        print("Warning: Model does not support probability prediction")
    
    # Compute metrics
    metrics = compute_metrics(y_test, y_pred, y_pred_proba)
    
    # Print metrics
    print(f"\nClassification Metrics (Test Set):")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    if 'roc_auc' in metrics and not np.isnan(metrics['roc_auc']):
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    # Cross-validation (if requested and data provided)
    if perform_cv and X_train is not None and y_train is not None:
        print(f"\nPerforming 5-fold cross-validation...")
        cv_results = cross_validate_model(model, X_train, y_train, cv_folds=5)
        metrics['cv_roc_auc_mean'] = cv_results['mean']
        metrics['cv_roc_auc_std'] = cv_results['std']
        metrics['cv_roc_auc_scores'] = cv_results['scores']
        print(f"  CV ROC-AUC: {cv_results['mean']:.4f} (+/- {cv_results['std']*2:.4f}) [95% CI]")
    
    # Bootstrap confidence intervals
    if bootstrap_ci and y_pred_proba is not None:
        print(f"\nComputing bootstrap 95% CI (n={n_bootstrap})...")
        try:
            auc_ci = bootstrap_confidence_interval(
                y_test, y_pred_proba, roc_auc_score, n_bootstrap=n_bootstrap
            )
            metrics['roc_auc_ci_lower'] = auc_ci['ci_lower']
            metrics['roc_auc_ci_upper'] = auc_ci['ci_upper']
            print(f"  ROC-AUC 95% CI: [{auc_ci['ci_lower']:.4f}, {auc_ci['ci_upper']:.4f}]")
        except Exception as e:
            print(f"  Bootstrap failed: {e}")
    
    # Classification report
    if class_names is None:
        class_names = ["No Alzheimer's", "Alzheimer's"]
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Create results directory
    os.makedirs(results_dir, exist_ok=True)
    
    # Plot ROC curve (if probabilities available)
    if y_pred_proba is not None:
        roc_path = os.path.join(results_dir, 
                               f'roc_curve_{model_name.lower().replace(" ", "_")}.png')
        plot_roc_curve(y_test, y_pred_proba, model_name, save_path=roc_path)
    
    # Plot confusion matrix
    cm_path = os.path.join(results_dir, 
                          f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    plot_confusion_matrix(y_test, y_pred, model_name, class_names=class_names,
                         save_path=cm_path)
    
    return metrics


def compare_models(models: Dict, X_test, y_test, 
                  results_dir: str = 'results',
                  class_names: list = None,
                  perform_cv: bool = False,
                  X_train=None, y_train=None,
                  bootstrap_ci: bool = False,
                  n_bootstrap: int = 1000,
                  export_csv: str = None) -> Dict[str, Dict[str, float]]:
    """
    Evaluate and compare multiple models.
    
    Parameters:
    -----------
    models : dict
        Dictionary of model_name: model pairs
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test labels
    results_dir : str
        Directory to save results
    class_names : list, optional
        Names of classes
    perform_cv : bool
        Whether to perform cross-validation
    X_train : pd.DataFrame, optional
        Training features (for CV)
    y_train : pd.Series, optional
        Training labels (for CV)
    
    Returns:
    --------
    dict
        Dictionary of model_name: metrics pairs
    """
    all_metrics = {}
    
    for model_name, model in models.items():
        metrics = evaluate_model(
            model, X_test, y_test, model_name, results_dir,
            class_names=class_names,
            perform_cv=perform_cv,
            X_train=X_train, y_train=y_train,
            bootstrap_ci=bootstrap_ci,
            n_bootstrap=n_bootstrap
        )
        all_metrics[model_name] = metrics
    
    # Export metrics to CSV (research reproducibility)
    if export_csv:
        rows = []
        for name, m in all_metrics.items():
            row = {'model': name, **{k: v for k, v in m.items() if isinstance(v, (int, float, np.floating)) and not isinstance(v, (list, dict))}}
            rows.append(row)
        df_metrics = pd.DataFrame(rows)
        os.makedirs(os.path.dirname(export_csv) or '.', exist_ok=True)
        df_metrics.to_csv(export_csv, index=False)
        print(f"\nMetrics exported to: {export_csv}")
    
    # Print comparison
    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}")
    print(f"{'Model':<22} {'Accuracy':<10} {'ROC-AUC':<12} {'95% CI':<22} {'F1':<8}")
    print("-" * 80)
    
    for model_name, metrics in all_metrics.items():
        roc = metrics.get('roc_auc', np.nan)
        roc_str = f"{roc:.4f}" if not np.isnan(roc) else "N/A"
        ci_str = "-"
        if 'roc_auc_ci_lower' in metrics and 'roc_auc_ci_upper' in metrics:
            ci_str = f"[{metrics['roc_auc_ci_lower']:.3f}-{metrics['roc_auc_ci_upper']:.3f}]"
        print(f"{model_name:<22} {metrics['accuracy']:<10.4f} {roc_str:<12} {ci_str:<22} {metrics['f1']:<8.4f}")
    
    return all_metrics


if __name__ == "__main__":
    print("Evaluation module ready.")
    print("This module provides evaluation functions for the classification pipeline.")
    print("Run main.py to evaluate models.")
