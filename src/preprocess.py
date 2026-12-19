"""
Data Preprocessing Module

Handles missing value imputation, optional feature engineering,
feature scaling, and data splitting for the classification pipeline.
"""

import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def impute_missing_values(X: pd.DataFrame, 
                         strategy: str = 'mean',
                         k: int = 5) -> Tuple[pd.DataFrame, object]:
    """
    Impute missing values in the dataset.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Input features with potential missing values
    strategy : str
        Imputation strategy ('mean', 'median', 'most_frequent', 'knn')
    k : int
        Number of neighbors for KNN imputation (if strategy='knn')
    
    Returns:
    --------
    tuple
        (X_imputed, imputer)
    """
    if strategy == 'knn':
        imputer = KNNImputer(n_neighbors=k)
    else:
        imputer = SimpleImputer(strategy=strategy)
    
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index
    )
    
    return X_imputed, imputer


def scale_features(X_train: pd.DataFrame, 
                  X_test: pd.DataFrame = None,
                  X_val: pd.DataFrame = None,
                  scaler: StandardScaler = None) -> Tuple:
    """
    Scale features using StandardScaler.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    X_test : pd.DataFrame, optional
        Test features
    X_val : pd.DataFrame, optional
        Validation features
    scaler : StandardScaler, optional
        Pre-fitted scaler (for inference)
    
    Returns:
    --------
    tuple
        Scaled features and fitted scaler
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
    else:
        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
    
    result = [X_train_scaled, scaler]
    
    if X_test is not None:
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        result.append(X_test_scaled)
    
    if X_val is not None:
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val),
            columns=X_val.columns,
            index=X_val.index
        )
        result.append(X_val_scaled)
    
    return tuple(result)


def prepare_data(df: pd.DataFrame,
                target_col: str = 'diagnosis',
                feature_cols: list = None,
                test_size: float = 0.2,
                val_size: float = 0.1,
                random_state: int = 42,
                imputation_strategy: str = 'mean') -> dict:
    """
    Complete data preprocessing pipeline for the current classification dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset (must be validated against schema)
    target_col : str
        Name of target column
    feature_cols : list, optional
        List of feature columns (if None, uses all except target)
    test_size : float
        Proportion of data for testing
    val_size : float
        Proportion of training data for validation
    random_state : int
        Random seed
    imputation_strategy : str
        Missing value imputation strategy
    
    Returns:
    --------
    dict
        Dictionary with preprocessed data and transformers
    """
    df = df.copy()
    
    # Separate features and target
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col != target_col]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Initial train/test split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Split remaining data into train/validation
    if val_size > 0:
        val_size_adjusted = val_size / (1 - test_size)  # Adjust for already split test
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, 
            test_size=val_size_adjusted, 
            random_state=random_state, 
            stratify=y_temp
        )
    else:
        X_train, X_val, y_train, y_val = X_temp, None, y_temp, None
    
    # Impute missing values
    X_train_imputed, imputer = impute_missing_values(X_train, strategy=imputation_strategy)
    
    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    if X_val is not None:
        X_val_imputed = pd.DataFrame(
            imputer.transform(X_val),
            columns=X_val.columns,
            index=X_val.index
        )
    else:
        X_val_imputed = None
    
    # Scale features
    X_train_scaled, scaler = scale_features(X_train_imputed)
    _, _, X_test_scaled = scale_features(X_train_imputed, X_test=X_test_imputed, scaler=scaler)
    
    if X_val_imputed is not None:
        _, _, X_val_scaled = scale_features(X_train_imputed, X_test=X_val_imputed, scaler=scaler)
    else:
        X_val_scaled = None
    
    return {
        'X_train': X_train_scaled,
        'X_val': X_val_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'feature_names': feature_cols,
        'imputer': imputer,
        'scaler': scaler,
        'n_samples': len(df),
        'n_features': len(feature_cols),
        'class_distribution': y.value_counts().to_dict()
    }


if __name__ == "__main__":
    # Test preprocessing pipeline
    import sys
    import os
    
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from validate_schema import load_and_validate
    
    print("Testing preprocessing pipeline...")
    
    # Try to load placeholder schema
    schema_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'placeholder_schema.csv')
    
    try:
        df = pd.read_csv(schema_path, comment='#')
        print(f"Loaded schema with {len(df)} rows (header only)")
        print("Preprocessing pipeline structure ready.")
        print("Note: Full preprocessing requires actual data with values.")
    except Exception as e:
        print(f"Error: {e}")
        print("Pipeline structure created. Ready for real data.")
