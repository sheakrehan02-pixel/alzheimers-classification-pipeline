# Next Steps

This project is **actively in progress**.

## Already in place

- Schema checks for the current CSV
- Preprocessing, train/validation/test split
- Logistic regression and random forest
- Cross-validation, bootstrap confidence intervals
- Feature importance plots
- Feature-set ablation
- Label audit with tests

## Current priorities

0. Ask the dataset author on Kaggle whether the recovered rule matches how labels were generated
1. Keep every public description aligned with the synthetic dataset and the actual label
2. Add a small command-line demo that scores one row from the same schema
3. Add error analysis: which kinds of rows the model misses
4. Tune models only after the evaluation story is clear
5. If real, approved patient-level data becomes available later, treat that as a new task and retrain from scratch

## Not done yet

- Real clinical or ADNI data
- External validation
- A user interface
- Clinical validation of any kind

## Success criteria for the current stage

- The repo can be opened by someone else without being misled
- The pipeline runs from a clean setup
- Results include both headline metrics and the ablation check
- Limitations are written next to the numbers
