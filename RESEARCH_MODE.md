# Research Mode

`--research` adds extra evaluation on top of the normal pipeline run.

```bash
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```

## What it adds

| Component | Description |
|-----------|-------------|
| Baseline model | Logistic regression, always trained |
| 5-fold cross-validation | Stratified CV ROC-AUC on the training split |
| Bootstrap 95% CI | 1000 bootstrap samples for test ROC-AUC |
| Metrics export | `results/research_metrics.csv` |
| Feature-set ablation | `results/ablation_metrics.csv` |

## Why ablation is included

On this synthetic dataset, overall accuracy can look strong even when most columns carry little signal. Ablation retrains the same model types on:

1. all features
2. cognitive / functional / symptom features only
3. demographic, lifestyle, history, and lab features only

Use that table before describing the model as an Alzheimer's risk tool.

## Reproducibility

- Random seed: 42
- Split: 80% train, 10% validation, 10% test unless overridden
- Always record that the current data source is the synthetic Kaggle Alzheimer's dataset
