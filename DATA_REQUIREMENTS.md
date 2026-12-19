# Data Requirements

The current pipeline expects one CSV with the columns below.

## Required columns

| Column | Type | Meaning in the current dataset |
|--------|------|--------------------------------|
| `age` | numeric | Age in years |
| `sex` | binary | 0 = male, 1 = female |
| `Ethnicity` | coded | Dataset ethnicity code |
| `EducationLevel` | coded | Dataset education code |
| `BMI` | numeric | Body mass index |
| `Smoking` | binary | Smoking status |
| `AlcoholConsumption` | numeric | Weekly alcohol units |
| `PhysicalActivity` | numeric | Weekly activity hours |
| `DietQuality` | numeric | Diet quality score |
| `SleepQuality` | numeric | Sleep quality score |
| `FamilyHistoryAlzheimers` | binary | Family history flag |
| `CardiovascularDisease` | binary | History flag |
| `Diabetes` | binary | History flag |
| `Depression` | binary | History flag |
| `HeadInjury` | binary | History flag |
| `Hypertension` | binary | History flag |
| `SystolicBP` | numeric | Systolic blood pressure |
| `DiastolicBP` | numeric | Diastolic blood pressure |
| `CholesterolTotal` | numeric | Total cholesterol |
| `CholesterolLDL` | numeric | LDL cholesterol |
| `CholesterolHDL` | numeric | HDL cholesterol |
| `CholesterolTriglycerides` | numeric | Triglycerides |
| `MMSE` | numeric | Mini-Mental State Examination score |
| `FunctionalAssessment` | numeric | Functional assessment score |
| `MemoryComplaints` | binary | Memory complaints flag |
| `BehavioralProblems` | binary | Behavioral problems flag |
| `ADL` | numeric | Activities of daily living score |
| `Confusion` | binary | Symptom flag |
| `Disorientation` | binary | Symptom flag |
| `PersonalityChanges` | binary | Symptom flag |
| `DifficultyCompletingTasks` | binary | Symptom flag |
| `Forgetfulness` | binary | Symptom flag |
| `diagnosis` | binary | 0 = No Alzheimer's, 1 = Alzheimer's |

A header-only template is in `data/placeholder_schema.csv`.

## Notes

- The current training file is synthetic.
- Schema validation checks that these columns exist and that `diagnosis` is 0/1.
- Extra quality notes, such as diastolic blood pressure higher than systolic blood pressure, are printed as warnings.
