"""
Model Training Module

Provides modular model definitions for the Alzheimer's classification pipeline.
Models can be easily swapped or extended.
"""

import os
import pickle
from typing import Dict, Any, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin

# XGBoost import is deferred to avoid import errors if library can't load
XGBOOST_AVAILABLE = None  # Will be checked when needed

def _check_xgboost_available():
    """Check if XGBoost is available and can be imported."""
    global XGBOOST_AVAILABLE
    if XGBOOST_AVAILABLE is None:
        try:
            import xgboost as xgb
            XGBOOST_AVAILABLE = True
        except (ImportError, Exception):
            XGBOOST_AVAILABLE = False
    return XGBOOST_AVAILABLE


def create_logistic_regression(**kwargs) -> LogisticRegression:
    """
    Create Logistic Regression baseline model for comparison.
    """
    default_params = {
        'max_iter': 2000,
        'class_weight': 'balanced',
        'random_state': 42,
        'solver': 'lbfgs',
        'C': 0.5,  # Stronger regularization for stability
        'tol': 1e-4
    }
    default_params.update(kwargs)
    return LogisticRegression(**default_params)


def create_random_forest(**kwargs) -> RandomForestClassifier:
    """
    Create Random Forest classifier with default parameters for this classification task.
    
    Parameters:
    -----------
    **kwargs : dict
        Additional RandomForestClassifier parameters
    
    Returns:
    --------
    RandomForestClassifier
        Configured Random Forest model
    """
    default_params = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'class_weight': 'balanced',  # Handle class imbalance
        'random_state': 42,
        'n_jobs': -1
    }
    default_params.update(kwargs)
    
    return RandomForestClassifier(**default_params)


def create_xgboost(**kwargs) -> Optional[Any]:
    """
    Create XGBoost classifier with default parameters.
    
    Parameters:
    -----------
    **kwargs : dict
        Additional XGBClassifier parameters
    
    Returns:
    --------
    XGBClassifier or None
        Configured XGBoost model (None if XGBoost not available)
    """
    if not _check_xgboost_available():
        return None
    
    try:
        import xgboost as xgb
    except (ImportError, Exception) as e:
        print(f"Warning: XGBoost could not be loaded: {e}")
        return None
    
    default_params = {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'random_state': 42,
        'eval_metric': 'logloss',
        'use_label_encoder': False,
        'n_jobs': -1
    }
    default_params.update(kwargs)
    
    # Calculate scale_pos_weight for class imbalance
    if 'scale_pos_weight' not in kwargs and 'y_train' in kwargs:
        y_train = kwargs.pop('y_train')
        pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        default_params['scale_pos_weight'] = pos_weight
    
    return xgb.XGBClassifier(**default_params)


def train_model(model: BaseEstimator,
               X_train, y_train,
               X_val=None, y_val=None,
               model_name: str = "model") -> BaseEstimator:
    """
    Train a model with optional validation set.
    
    Parameters:
    -----------
    model : BaseEstimator
        Model to train
    X_train : pd.DataFrame or np.ndarray
        Training features
    y_train : pd.Series or np.ndarray
        Training labels
    X_val : pd.DataFrame or np.ndarray, optional
        Validation features
    y_val : pd.Series or np.ndarray, optional
        Validation labels
    model_name : str
        Name of the model for logging
    
    Returns:
    --------
    BaseEstimator
        Trained model
    """
    print(f"Training {model_name}...")
    
    # Fit model
    model.fit(X_train, y_train)
    
    # Evaluate on validation set if provided
    if X_val is not None and y_val is not None:
        from sklearn.metrics import accuracy_score, roc_auc_score
        y_val_pred = model.predict(X_val)
        y_val_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
        
        val_acc = accuracy_score(y_val, y_val_pred)
        print(f"  Validation Accuracy: {val_acc:.4f}")
        
        if y_val_proba is not None:
            try:
                val_auc = roc_auc_score(y_val, y_val_proba)
                print(f"  Validation ROC-AUC: {val_auc:.4f}")
            except ValueError:
                pass
    
    print(f"  {model_name} training complete")
    return model


def train_all_models(X_train, y_train,
                    X_val=None, y_val=None,
                    models_dir: str = 'models',
                    random_state: int = 42,
                    include_xgboost: bool = True,
                    include_baseline: bool = False) -> Dict[str, BaseEstimator]:
    """
    Train all available models.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training labels
    X_val : pd.DataFrame, optional
        Validation features
    y_val : pd.Series, optional
        Validation labels
    models_dir : str
        Directory to save models
    random_state : int
        Random seed
    include_xgboost : bool
        Whether to include XGBoost (if available)
    
    Returns:
    --------
    dict
        Dictionary of trained models
    """
    models = {}
    os.makedirs(models_dir, exist_ok=True)
    
    # Logistic Regression baseline (research comparison)
    if include_baseline:
        print("\n" + "="*60)
        print("Training Logistic Regression (Baseline)...")
        print("="*60)
        lr_model = create_logistic_regression(random_state=random_state)
        lr_model = train_model(lr_model, X_train, y_train, X_val, y_val, "Logistic Regression")
        models['logistic_regression'] = lr_model
        save_model(lr_model, os.path.join(models_dir, 'logistic_regression.pkl'),
                  metadata={'model_type': 'LogisticRegression'})
    
    # Random Forest
    print("\n" + "="*60)
    print("Training Random Forest Classifier...")
    print("="*60)
    rf_model = create_random_forest(random_state=random_state)
    rf_model = train_model(rf_model, X_train, y_train, X_val, y_val, "Random Forest")
    models['random_forest'] = rf_model
    
    # Save Random Forest
    save_model(rf_model, os.path.join(models_dir, 'random_forest.pkl'),
              metadata={'model_type': 'RandomForest', 'n_estimators': 100})
    
    # XGBoost (if available and requested)
    if include_xgboost and _check_xgboost_available():
        print("\n" + "="*60)
        print("Training XGBoost Classifier...")
        print("="*60)
        xgb_model = create_xgboost(random_state=random_state, y_train=y_train)
        if xgb_model is not None:
            xgb_model = train_model(xgb_model, X_train, y_train, X_val, y_val, "XGBoost")
            models['xgboost'] = xgb_model
            
            # Save XGBoost
            save_model(xgb_model, os.path.join(models_dir, 'xgboost.pkl'),
                      metadata={'model_type': 'XGBoost', 'n_estimators': 100})
    elif include_xgboost:
        print("\nXGBoost not available. Install with: pip install xgboost")
    
    return models


def save_model(model: BaseEstimator, filepath: str, metadata: Dict[str, Any] = None):
    """
    Save trained model to disk.
    
    Parameters:
    -----------
    model : BaseEstimator
        Trained model
    filepath : str
        Path to save model
    metadata : dict, optional
        Additional metadata to save
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    save_dict = {
        'model': model,
        'metadata': metadata or {}
    }
    
    with open(filepath, 'wb') as f:
        pickle.dump(save_dict, f)
    
    print(f"Model saved to: {filepath}")


def load_model(filepath: str) -> Dict[str, Any]:
    """
    Load trained model from disk.
    
    Parameters:
    -----------
    filepath : str
        Path to saved model
    
    Returns:
    --------
    dict
        Dictionary with 'model' and 'metadata' keys
    """
    with open(filepath, 'rb') as f:
        save_dict = pickle.load(f)
    
    return save_dict


if __name__ == "__main__":
    print("Model training module ready.")
    print("This module provides functions for training classification models.")
    print("Run main.py to train models.")
