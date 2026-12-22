# Alzheimer's Classification ML Pipeline

**Status: actively working on this project**

This is a work-in-progress Python machine learning project. It trains and evaluates binary classifiers that predict the diagnosis label in a public **synthetic** Alzheimer's dataset.

It is a learning / portfolio project for practicing an end-to-end ML workflow: data checks, preprocessing, model training, evaluation, and interpretation. It is **not** a clinical tool, **not** an ADNI study, and **not** a blood-brain barrier biomarker model.

## Main finding

**The diagnosis label follows one short rule.** Two or more warning signs plus an MMSE below 24 reproduces 95.6% of held-out labels, slightly more than a random forest using all 32 columns (94.9%). Models that score around 95% on this popular dataset are rediscovering that rule.

![The label switches on at two signs plus a low MMSE](results/label_audit.png)

Full write-up: [LABEL_AUDIT.md](LABEL_AUDIT.md)

## What this project currently does

- Loads a CSV of 2,149 synthetic patient-like rows
- Validates the expected columns
- Runs exploratory plots
- Splits the data into train / validation / test sets
- Trains logistic regression and a random forest
- Reports accuracy, F1, ROC-AUC, cross-validation, and bootstrap confidence intervals
- Runs a feature-set ablation so the accuracy number can be interpreted honestly
- Audits the label itself and recovers the rule behind it
- Saves plots and metrics under `results/`

## Current dataset

The training file is adapted from:

- **Source:** [Alzheimer's Disease Dataset](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset) by Rabie El Kharoua
- **File:** `alzheimers_disease_data.csv`
- **License:** CC BY 4.0
- **Important:** the Kaggle data card states that this dataset was **synthetically generated for educational use** and may not reflect real-world data

The label is:

- `diagnosis = 0`: No Alzheimer's
- `diagnosis = 1`: Alzheimer's

This is **not** cognitively normal vs early MCI, and the file does **not** contain ADNI records or blood-brain barrier biomarkers such as plasma NfL, GFAP, albumin ratio, IL-6, TNF-α, CRP, or APOE4.

See [YOUR_DATA_GUIDE.md](YOUR_DATA_GUIDE.md) and [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md).

## Project structure

```
.
├── data/
│   ├── placeholder_schema.csv
│   └── alzheimers_disease_data_adapted.csv
├── scripts/
│   └── adapt_alzheimers_disease_data.py
├── src/
│   ├── validate_schema.py
│   ├── eda.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── ablation.py
│   ├── label_audit.py
│   └── explain.py
├── tests/
├── results/
├── main.py
├── LABEL_AUDIT.md
├── RESULTS.md
├── RESEARCH_MODE.md
├── NEXT_STEPS.md
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```

If Matplotlib cannot write its config directory:

```bash
export MPLCONFIGDIR="$(pwd)/.mplconfig"
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```

Label audit and tests:

```bash
python src/label_audit.py
pytest -q
```

## How to read the current results

A high score on this file does **not** mean the model can detect Alzheimer's in real patients.

On the current synthetic data, the useful signal is concentrated in cognitive and functional columns such as `FunctionalAssessment`, `ADL`, `MMSE`, and `MemoryComplaints`. Demographic, lifestyle, history, and lab columns perform near chance when used alone. The ablation output in `results/ablation_metrics.csv` is there to make that visible.

Current numbers and interpretation are in [RESULTS.md](RESULTS.md).

## Limitations

- The dataset is synthetic and educational, not a real clinical cohort
- Some rows are clinically implausible, including diastolic blood pressure higher than systolic blood pressure
- Cognitive and functional scores are closely tied to the diagnosis label
- There is no external validation set
- Hyperparameters are defaults; this is still in progress
- Results must not be used for diagnosis, screening, or patient care

## What I am working on next

See [NEXT_STEPS.md](NEXT_STEPS.md). The short version:

1. Keep the documentation and results honest
2. Add a simple prediction demo for one row of the same synthetic schema
3. Improve evaluation and error analysis
4. Only later, if real approved data becomes available, retrain on a real cohort and rewrite the task around that data

## Resume-safe description

> Audited a public synthetic Alzheimer's dataset and recovered the rule behind its labels: a five-column rule matched 95.6% of held-out rows, versus 94.9% for a random forest on all 32 columns. Built the supporting Python pipeline with cross-validation, ablation, bootstrap intervals, and tests.

## Disclaimer

This repository is for education and portfolio demonstration only. It is not intended for clinical diagnosis or medical decision-making.
