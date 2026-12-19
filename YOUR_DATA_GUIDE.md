# Data Guide

## Current training file

Use:

- `data/alzheimers_disease_data_adapted.csv`

This file was adapted from the public Kaggle dataset:

- https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset
- Author: Rabie El Kharoua
- License: CC BY 4.0
- The data card states that the dataset is **synthetic** and intended for education

The original download is usually:

- `~/Downloads/alzheimers_disease_data.csv`

## What the columns are

The current file contains:

- demographics: age, sex, ethnicity, education
- lifestyle: BMI, smoking, alcohol, activity, diet, sleep
- history: family history, cardiovascular disease, diabetes, depression, head injury, hypertension
- labs / vitals: blood pressure and cholesterol measures
- cognitive / functional scores: MMSE, FunctionalAssessment, MemoryComplaints, BehavioralProblems, ADL
- symptoms: Confusion, Disorientation, PersonalityChanges, DifficultyCompletingTasks, Forgetfulness
- label: `diagnosis` (`0` = No Alzheimer's, `1` = Alzheimer's)

## How to rebuild the adapted CSV

```bash
python scripts/adapt_alzheimers_disease_data.py \
  --input /path/to/alzheimers_disease_data.csv \
  --output data/alzheimers_disease_data_adapted.csv
```

The adapter:

- renames `Age`, `Gender`, and `Diagnosis`
- drops `PatientID` and `DoctorInCharge`
- keeps numeric feature columns

## Files that should not be used as training data

These are reference materials only:

- aggregated biomarker subtype tables
- gene-level FTD test results

They are not patient-level rows for this classifier.

## Run the pipeline

```bash
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```
