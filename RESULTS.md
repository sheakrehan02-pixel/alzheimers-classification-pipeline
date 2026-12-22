# Current Results

**Status:** actively working on this project  
**Data:** synthetic Kaggle Alzheimer's dataset, 2,149 rows  
**Task:** predict `diagnosis` (`0` = No Alzheimer's, `1` = Alzheimer's)  
**Split:** stratified train / validation / test, seed 42  
**Test set size:** 430 rows

These numbers describe this synthetic file only. They are not clinical performance.

## Held-out test metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | ROC-AUC 95% CI | 5-fold CV ROC-AUC |
|-------|----------|-----------|--------|----|---------|----------------|-------------------|
| Logistic regression | 0.812 | 0.692 | 0.842 | 0.760 | 0.883 | 0.847–0.915 | 0.902 ± 0.025 |
| Random forest | 0.944 | 0.938 | 0.901 | 0.919 | 0.942 | 0.912–0.968 | 0.951 ± 0.019 |

A majority-class baseline on the full file is 64.6% accuracy, because 1,389 of 2,149 rows are labeled No Alzheimer's.

## Feature-set ablation

This is the more important table.

| Feature set | Features | Random forest accuracy | Random forest ROC-AUC | Logistic regression ROC-AUC |
|-------------|----------|------------------------|-----------------------|-----------------------------|
| All features | 32 | 0.944 | 0.942 | 0.883 |
| Cognitive / functional / symptom only | 10 | 0.951 | 0.944 | 0.887 |
| Demographic, lifestyle, history, and labs only | 22 | 0.612 | 0.476 | 0.516 |

The cognitive-only model matches or slightly beats the full model. The risk/lab/lifestyle model is near chance.

## Why the scores stop near 95%

The label itself follows a five-column rule with about 4% random-looking exceptions. See [LABEL_AUDIT.md](LABEL_AUDIT.md).

## What the random forest is using

Top features by impurity importance:

1. FunctionalAssessment
2. ADL
3. MMSE
4. MemoryComplaints
5. BehavioralProblems

Those are cognitive and functional measures. They are closely related to the diagnosis label in this file.

SHAP summary plots in `results/` show the same pattern: the largest average impacts come from functional and cognitive columns.

## Data-quality notes

- The source data card says the dataset is synthetic and educational
- 176 rows have diastolic blood pressure higher than systolic blood pressure
- Most non-cognitive columns have near-zero correlation with the label
- There is no second dataset for external validation

## How to talk about these results

Accurate:

> On a public synthetic Alzheimer's classification dataset, a random forest reached about 94% test accuracy. Ablation showed that this came mainly from cognitive and functional scores. Demographic and lab features alone were near chance.

Inaccurate:

> The model detects early Alzheimer's from blood-brain barrier biomarkers with 94% accuracy.

## Reproduce

```bash
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```

Source files:

- `results/research_metrics.csv`
- `results/ablation_metrics.csv`
- plots in `results/`
