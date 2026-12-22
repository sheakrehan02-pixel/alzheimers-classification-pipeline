# Reading Alzheimer's from handwriting, and testing how much of it is just time

This project uses **real patients**: handwriting measurements from 174 people, 89 with Alzheimer's disease and 85 healthy, in the public [DARWIN dataset](data/DARWIN_SOURCE.md) (CC BY 4.0).

It is a student research project. It is not a clinical tool and must not be used to judge anyone's health.

## Main finding

**One number, how long people take on average, gets most of the way to a model with 450 measurements.**

![Performance of five models, from a stopwatch to a random forest](results/handwriting.png)

| Model | Inputs | AUC (95% interval) | Accuracy |
|---|---:|---:|---:|
| Stopwatch | 1 | 0.91 (0.86 to 0.95) | 82% |
| Time on each task | 25 | 0.95 (0.92 to 0.98) | 86% |
| Everything, logistic regression | 450 | 0.94 (0.91 to 0.97) | 83% |
| Everything, random forest | 450 | **0.96 (0.94 to 0.98)** | **88%** |
| Everything except timing, random forest | 375 | 0.95 (0.93 to 0.98) | 87% |

- **People with Alzheimer's took about 17 seconds on a typical task. Healthy people took about 11.**
- The full model does beat the stopwatch, by 0.06 in AUC (95% interval 0.03 to 0.09).
- Removing every timing column barely hurts, so the pen movements carry information too. Slowness is a shortcut, not the only signal.

## Why the way you test matters

With 450 columns and 174 people, some columns will match the diagnosis by luck. If you pick the best 20 columns using everyone, and only then split into training and test sets, the test is no longer fair.

| Labels | Best 20 chosen inside each fold | Best 20 chosen on everyone first |
|---|---:|---:|
| Real | 83% | 86% |
| **Shuffled, so 50% is the truth** | **51%** | **64%** (up to 73%) |

The right-hand column finds a "signal" in pure noise. That is one way a small medical dataset can produce impressive accuracy that would not hold up on new patients.

## What is known already

Others have found that timing matters in DARWIN, and several 2026 papers use strict nested testing, including [Fatima and colleagues in PLOS ONE](https://doi.org/10.1371/journal.pone.0361117). What this repository adds is small and specific: a one-number baseline that any new DARWIN model should have to beat, and a shuffled-label test that shows how large the selection error gets on this exact table.

## Limits

- 174 people from one study, measured on one kind of tablet. Nothing here has been checked on a second group.
- About half of this group has Alzheimer's. In the general public the share is far lower, so the accuracy would not carry over.
- Slowness has many causes, such as arthritis, poor eyesight, medication or being unfamiliar with a tablet.
- Model settings were fixed after a first look at the data, so small differences between models mean little.

## Run it

```bash
pip install -r requirements.txt
python src/handwriting.py     # about 2 minutes
pytest -q
```

---

# Where this project started: a dataset that was not real

The first version trained on a popular Kaggle file. Its own page says the data is synthetic. Checking that file closely led to a second finding, and to dropping it as a source of medical claims.

**The diagnosis label follows one short rule.** Two or more warning signs plus an MMSE below 24 reproduces 95.6% of held-out labels, slightly more than a random forest using all 32 columns (94.9%). Models that score around 95% on it are rediscovering that rule, not learning about Alzheimer's.

![The label switches on at two signs plus a low MMSE](results/label_audit.png)

Full write-up: [LABEL_AUDIT.md](LABEL_AUDIT.md). The rest of this page describes that older pipeline.

## What the older pipeline does

- Loads a CSV of 2,149 synthetic patient-like rows
- Validates the expected columns
- Runs exploratory plots
- Splits the data into train / validation / test sets
- Trains logistic regression and a random forest
- Reports accuracy, F1, ROC-AUC, cross-validation, and bootstrap confidence intervals
- Runs a feature-set ablation so the accuracy number can be interpreted honestly
- Audits the label itself and recovers the rule behind it
- Saves plots and metrics under `results/`

## The synthetic dataset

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

## Limitations of the synthetic pipeline

- The dataset is synthetic and educational, not a real clinical cohort
- Some rows are clinically implausible, including diastolic blood pressure higher than systolic blood pressure
- Cognitive and functional scores are closely tied to the diagnosis label
- There is no external validation set
- Hyperparameters are defaults; this is still in progress
- Results must not be used for diagnosis, screening, or patient care

## What I am working on next

1. Test the stopwatch baseline on a second group of real people
2. Ask which few tasks are worth keeping, with the choice made inside each fold
3. See [NEXT_STEPS.md](NEXT_STEPS.md)

## Resume-safe description

> Built and tested models on handwriting data from 174 real participants (89 with Alzheimer's) using repeated cross-validation, and showed that a single timing measure reaches an AUC of 0.91 against 0.96 for a 450-feature random forest.
>
> Audited a public synthetic Alzheimer's dataset and recovered the rule behind its labels: a five-column rule matched 95.6% of held-out rows, versus 94.9% for a random forest on all 32 columns. Built the supporting Python pipeline with cross-validation, ablation, bootstrap intervals, and tests.

## Disclaimer

This repository is for education and portfolio demonstration only. It is not intended for clinical diagnosis or medical decision-making.
