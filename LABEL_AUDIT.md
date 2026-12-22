# What the "diagnosis" column really is

**The label in this dataset can be reproduced by one short rule, plus about 4% random-looking exceptions.** A model trained on it is learning that rule, not Alzheimer's disease.

## The rule

Count four warning signs:

1. `FunctionalAssessment` below 5
2. `ADL` below 5
3. `MemoryComplaints` = 1
4. `BehavioralProblems` = 1

If there are **two or more signs and `MMSE` is below 24**, the row is labeled Alzheimer's. Otherwise it is not.

![Share of rows labeled Alzheimer's by number of warning signs](results/label_audit.png)

Bars are 95% Wilson intervals.

## Evidence

| Check | Result |
|---|---|
| Accuracy on 430 held-out rows | 95.6% (95% CI 93.2 to 97.2) |
| Random forest, all 32 columns, same rows | 94.9% |
| Splits where the search found these exact cut-offs | 20 of 20 |
| Rows that break the rule | 93 of 2,149 (4.3%) |
| Can the other columns predict which rows break it? | No clear sign: AUC 0.53 (95% CI 0.48 to 0.60) |

The cut-offs are searched on the training split only, then scored once on the test split. The exception rate is about the same whichever way the rule points (4.1% and 4.7%), which is what flipping labels at random would look like.

## Why it matters

- **There is a ceiling near 96%.** If the exceptions are random, no honest model can do much better on average. A small test set can land a little above that by luck. A score of 98 or 99% on this file is a reason to look for leakage.
- **The other 27 columns are decoration.** Age, family history, cholesterol and the rest carry almost no information about the label here. In real people, age and family history matter a great deal.
- **Feature importance shows the rule, not biology.** The five top features in `RESULTS.md` are exactly the five columns in the rule.

## What others have found

- [Chaudhari and colleagues (2026)](https://doi.org/10.62441/actainnovations.vi.2024) examined this same file. They concluded that it was generated rather than measured, and that the label looked like it was "built from thresholds on a few variables". They did not say which thresholds. This audit recovers them, and estimates how many rows break the rule.
- [Gibson, White, Collins and Barnett (2026)](https://doi.org/10.1186/s12916-026-04981-y) traced two other Kaggle datasets, on stroke and diabetes, into published prediction models. Several of those papers have since been retracted.
- A full-text search of OpenAlex on December 21, 2026 found 53 works that mention this dataset's author together with Alzheimer's and Kaggle. That is an upper estimate of how many used this file, because the papers have not been read one by one.

No earlier work stating the exact rule turned up in that search. It may still exist, for example in a Kaggle notebook.

## What this does not show

- The dataset's author has not confirmed the rule. It is inferred from the data.
- The rule family was chosen after exploring the whole file with a decision tree, so the held-out score is a check on the cut-offs, not on the idea of the rule. The 20-split result and the noise test are the stronger evidence.
- There may be a small extra clause. Among rows with all four signs and an MMSE of 24 or higher, 3 of 4 are labeled Alzheimer's, which the rule gets wrong. Four rows are too few to settle it, and it would change the score by almost nothing.
- None of this says anything about diagnosing real patients.

## Reproduce

```bash
python src/label_audit.py
pytest -q
```
