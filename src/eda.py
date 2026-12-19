"""
Exploratory Data Analysis Module

Generates visualizations for the current Alzheimer's classification dataset.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_class_balance(y, class_names: list = None, save_path: str = None):
    """
    Plot class distribution.
    
    Parameters:
    -----------
    y : pd.Series or np.ndarray
        Target labels
    class_names : list, optional
        Names of classes (default: ["No Alzheimer's", "Alzheimer's"])
    save_path : str, optional
        Path to save the plot
    """
    if class_names is None:
        class_names = ["No Alzheimer's", "Alzheimer's"]
    
    class_counts = pd.Series(y).value_counts().sort_index()
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(class_names, class_counts.values, 
                   color=['steelblue', 'darkorange'], alpha=0.8)
    
    # Add count labels on bars
    for bar, count in zip(bars, class_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(class_counts.values)*0.01,
                f'{count}\n({count/len(y)*100:.1f}%)',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.ylabel('Count', fontsize=12)
    plt.title("Class Distribution\n(No Alzheimer's vs Alzheimer's)", fontsize=14, fontweight='bold')
    plt.ylim(0, max(class_counts.values) * 1.15)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class balance plot saved to: {save_path}")
    
    plt.close()


def plot_correlation_heatmap(df, save_path: str = None):
    """
    Plot correlation heatmap of features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with features
    save_path : str, optional
        Path to save the plot
    """
    # Compute correlation matrix (only numeric columns)
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1,
                cbar_kws={'label': 'Correlation Coefficient'},
                vmin=-1, vmax=1)
    plt.title('Feature Correlation Heatmap\n(Synthetic Alzheimer\'s Classification Dataset)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation heatmap saved to: {save_path}")
    
    plt.close()


def plot_feature_distributions(df, target_col: str = 'diagnosis', 
                              class_names: list = None,
                              save_path: str = None):
    """
    Plot distribution of features by class.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    target_col : str
        Name of target column
    class_names : list, optional
        Names of classes
    save_path : str, optional
        Path to save the plot
    """
    if class_names is None:
        class_names = ["No Alzheimer's", "Alzheimer's"]
    
    feature_cols = [col for col in df.columns if col != target_col and pd.api.types.is_numeric_dtype(df[col])]
    n_features = len(feature_cols)
    
    if n_features == 0:
        print("No numeric features to plot")
        return
    
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    if n_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, feature in enumerate(feature_cols):
        ax = axes[idx]
        
        # Plot distributions for each class
        control_data = df[df[target_col] == 0][feature].dropna()
        mci_data = df[df[target_col] == 1][feature].dropna()
        
        if len(control_data) > 0:
            ax.hist(control_data, bins=30, alpha=0.6, label=class_names[0], 
                   color='steelblue', density=True)
        if len(mci_data) > 0:
            ax.hist(mci_data, bins=30, alpha=0.6, label=class_names[1], 
                   color='darkorange', density=True)
        
        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'Distribution of {feature}', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    # Hide empty subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature distribution plot saved to: {save_path}")
    
    plt.close()


def perform_eda(df, target_col: str = 'diagnosis', results_dir: str = 'results'):
    """
    Complete EDA pipeline.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    target_col : str
        Name of target column
    results_dir : str
        Directory to save plots
    """
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    os.makedirs(results_dir, exist_ok=True)
    
    # Dataset summary
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    
    if missing.sum() == 0:
        print("  No missing values found")
    
    print(f"\nDataset Statistics:")
    print(df.describe())
    
    # Class balance
    if target_col in df.columns:
        print("\nGenerating class balance plot...")
        plot_class_balance(
            df[target_col],
            class_names=["No Alzheimer's", "Alzheimer's"],
            save_path=os.path.join(results_dir, 'class_balance.png')
        )
    
    # Correlation heatmap
    print("\nGenerating correlation heatmap...")
    plot_correlation_heatmap(
        df,
        save_path=os.path.join(results_dir, 'correlation_heatmap.png')
    )
    
    # Feature distributions
    print("\nGenerating feature distribution plots...")
    plot_feature_distributions(
        df,
        target_col=target_col,
        class_names=["No Alzheimer's", "Alzheimer's"],
        save_path=os.path.join(results_dir, 'feature_distributions.png')
    )
    
    print("\nEDA complete! All plots saved to:", results_dir)


if __name__ == "__main__":
    print("EDA module ready.")
    print("This module provides EDA functions for the current classification dataset.")
    print("Run main.py to perform EDA.")
