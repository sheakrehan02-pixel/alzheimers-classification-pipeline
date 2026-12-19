"""
Model Explainability Module

Provides feature importance analysis and SHAP value explanations for
the Alzheimer's classification models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional

# SHAP import is deferred to avoid import errors if library can't load
SHAP_AVAILABLE = None  # Will be checked when needed
shap = None

def _check_shap_available():
    """Check if SHAP is available and can be imported."""
    global SHAP_AVAILABLE, shap
    if SHAP_AVAILABLE is None:
        try:
            import shap as shap_module
            shap = shap_module
            SHAP_AVAILABLE = True
        except (ImportError, Exception):
            SHAP_AVAILABLE = False
    return SHAP_AVAILABLE


def plot_feature_importance(model, feature_names: list, model_name: str, 
                           top_n: int = 10, save_path: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Plot feature importance from tree-based models.
    
    Parameters:
    -----------
    model : BaseEstimator
        Trained model with feature_importances_ attribute
    feature_names : list
        Names of features
    model_name : str
        Name of the model
    top_n : int
        Number of top features to display
    save_path : str, optional
        Path to save the plot
    
    Returns:
    --------
    pd.DataFrame or None
        Feature importance DataFrame
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"Model {model_name} does not support feature importance.")
        return None
    
    importances = model.feature_importances_
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(importance_df)), importance_df['importance'], 
             color='steelblue', alpha=0.8)
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance - {model_name}\n(Synthetic Alzheimer\'s Classification)', 
              fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to: {save_path}")
    
    plt.close()
    
    return importance_df


def _positive_class_shap(shap_values):
    """Return SHAP values for the positive class."""
    if isinstance(shap_values, list):
        return shap_values[1]
    values = np.asarray(shap_values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def compute_shap_values(model, X_sample: pd.DataFrame, model_name: str, 
                       max_samples: int = 100) -> tuple:
    """
    Compute SHAP values for model explainability.
    
    Returns:
    --------
    tuple
        (explainer, shap_values, X_used) or (None, None, None) if SHAP unavailable
    """
    if not _check_shap_available():
        print("SHAP not available. Install with: pip install shap")
        return None, None, None
    
    # Limit samples for faster computation
    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(n=max_samples, random_state=42)
    
    try:
        # Use TreeExplainer for tree-based models
        explainer = shap.TreeExplainer(model)
        shap_values = _positive_class_shap(explainer.shap_values(X_sample))
        return explainer, shap_values, X_sample
    except Exception as e:
        print(f"Error computing SHAP values with TreeExplainer: {e}")
        # Fallback to KernelExplainer (slower but more general)
        try:
            print("Trying KernelExplainer...")
            X_kernel = X_sample.iloc[:50]
            explainer = shap.KernelExplainer(model.predict_proba, X_kernel)
            shap_values = _positive_class_shap(explainer.shap_values(X_kernel))
            return explainer, shap_values, X_kernel
        except Exception as e2:
            print(f"KernelExplainer also failed: {e2}")
            return None, None, None


def plot_shap_summary(shap_values: np.ndarray, X_sample: pd.DataFrame, 
                     feature_names: list, model_name: str, 
                     save_path: Optional[str] = None):
    """
    Plot SHAP summary plot.
    
    Parameters:
    -----------
    shap_values : np.ndarray
        SHAP values
    X_sample : pd.DataFrame
        Sample data
    feature_names : list
        Names of features
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    if not _check_shap_available() or shap_values is None:
        return
    
    try:
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                         show=False, plot_type="bar")
        plt.title(f'SHAP Feature Importance - {model_name}\n(Synthetic Alzheimer\'s Classification)', 
                  fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"SHAP summary plot saved to: {save_path}")
        
        plt.close()
    except Exception as e:
        print(f"Error plotting SHAP summary: {e}")


def explain_model(model, X_sample: pd.DataFrame, feature_names: list, 
                 model_name: str, results_dir: str = 'results', 
                 max_shap_samples: int = 100) -> Dict:
    """
    Complete explainability analysis for a model.
    
    Parameters:
    -----------
    model : BaseEstimator
        Trained model
    X_sample : pd.DataFrame
        Sample data (typically test set)
    feature_names : list
        Names of features
    model_name : str
        Name of the model
    results_dir : str
        Directory to save results
    max_shap_samples : int
        Maximum samples for SHAP computation
    
    Returns:
    --------
    dict
        Dictionary with importance data and SHAP explainer
    """
    print(f"\n{'='*60}")
    print(f"Explainability Analysis - {model_name}")
    print(f"{'='*60}")
    
    results = {}
    
    # Feature importance
    print("\nComputing feature importance...")
    importance_df = plot_feature_importance(
        model, feature_names, model_name,
        save_path=os.path.join(results_dir, 
                              f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
    )
    
    if importance_df is not None:
        print("\nTop Features by Importance:")
        print(importance_df.to_string(index=False))
        results['feature_importance'] = importance_df
    
    # SHAP values
    if _check_shap_available():
        print("\nComputing SHAP values...")
        explainer, shap_values, X_shap = compute_shap_values(
            model, X_sample, model_name, max_samples=max_shap_samples
        )
        
        if shap_values is not None:
            results['shap_explainer'] = explainer
            results['shap_values'] = shap_values
            
            # Plot SHAP summary
            plot_shap_summary(
                shap_values, X_shap, feature_names, model_name,
                save_path=os.path.join(results_dir, 
                                      f'shap_summary_{model_name.lower().replace(" ", "_")}.png')
            )
            print("SHAP analysis complete!")
        else:
            print("Could not compute SHAP values.")
    else:
        print("SHAP not available. Skipping SHAP analysis.")
        print("Install with: pip install shap")
    
    return results


def explain_models(models: Dict, X_test: pd.DataFrame, feature_names: list, 
                  results_dir: str = 'results') -> Dict[str, Dict]:
    """
    Explainability analysis for multiple models.
    
    Parameters:
    -----------
    models : dict
        Dictionary of model_name: model pairs
    X_test : pd.DataFrame
        Test features
    feature_names : list
        Names of features
    results_dir : str
        Directory to save results
    
    Returns:
    --------
    dict
        Dictionary of model_name: explainability_results pairs
    """
    all_explanations = {}
    
    for model_name, model in models.items():
        explanations = explain_model(
            model, X_test, feature_names, model_name, results_dir
        )
        all_explanations[model_name] = explanations
    
    return all_explanations


if __name__ == "__main__":
    print("Explainability module ready.")
    print("This module provides explainability functions for the classification models.")
    print("Run main.py to generate explanations.")
