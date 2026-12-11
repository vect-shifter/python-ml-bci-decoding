# Phase 2 Project: Classification Bake-Off

**Phase 2: Machine Learning Foundations** | Capstone for Phase 2 | ~4 to 6 hours

## What this project is

One dataset, four model families, one baseline, and one honest score for each. You
build every model inside a leak-free pipeline, tune it with an inner
cross-validation, and evaluate it with an outer one, so the number you report was
not chosen by the search. Then you prove that your evaluation caught leakage by
reproducing a fake result and fixing it. The last step is a two page report.

This is the first project in the course that looks like the work people actually
do: a comparison table, a figure, a leakage check, and a written conclusion.

## Why it matters

Every lecture in Phase 2 taught one piece. The project is where the pieces have to
fit: a pipeline, a search, a grouped or stratified split, three metrics, and a
leakage demo. If any of them is missing, the checker says which one.

It is also a rehearsal for Phase 4, where the same protocol runs on real EEG
features across subjects, and for Phase 5, where a neural network is added to the
table. The reporting format does not change.

## What you produce

```text
project-classification-bake-off/
|-- README.md                 this file
|-- bake_off.py               your comparison script, with TODOs to complete
|-- leakage_demo.py           your leaky versus clean demonstration
|-- report_template.md        copy to report.md and fill in
|-- check_project.py          grades your work
```

After you finish you should also have `report.md` and `bake_off_results.json`,
both written by your own code or by you.

## Dataset

The starter uses `load_breast_cancer`, which needs no download: 569 rows, 30
features, two classes, about 63 percent positive. It is small enough to run the
whole bake-off in a couple of minutes and clean enough that the models separate,
so differences between them come from the protocol rather than from luck.

You may swap in `load_wine` (178 rows, 13 features, three classes) or
`load_digits` (1797 rows, 64 features, ten classes). If you do, note the size and
the class balance in your report, and remember that ROC-AUC for more than two
classes needs `multi_class="ovr"` and `average="macro"`.

Do not use a dataset you have already tuned on. The bake-off is meant to be the
first time these models meet this data.

## Requirements

### 1. Four models plus a baseline, each inside a pipeline

| Model | Pipeline | Tune at least |
| :--- | :--- | :--- |
| Logistic regression | scaler, model | `C` |
| SVM, RBF kernel | scaler, model | `C`, `gamma` |
| Random forest | model, scaling optional | `max_depth`, `min_samples_leaf` |
| Gradient boosting or LDA | scaler if needed, model | one or two settings |
| Dummy, most frequent | model only | nothing |

Every model must be a `Pipeline` object, even when it has only one step, so that
nothing is fitted outside cross-validation. Logistic regression and SVM must have
a scaler inside that pipeline. No preprocessing outside a pipeline: if a step
learns anything from the rows, including a mean, it belongs inside.

### 2. Nested cross-validation

```text
outer: 5-fold StratifiedKFold, shuffle, seed 42   <- the reported score
inner: 3-fold StratifiedKFold inside GridSearchCV <- the tuning
```

The outer score is the honest one. If your dataset has subject or session groups,
use `GroupKFold` or `LeaveOneGroupOut` for the outer loop and say why in the
report.

### 3. Three metrics

Report mean and standard deviation across outer folds for:

- balanced accuracy
- ROC-AUC
- Cohen's kappa

Accuracy alone is not enough, and the dummy row is there to show why.

### 4. A leakage demonstration

`leakage_demo.py` must reproduce one real leak and its fix, with numbers:

- leaky: feature selection before cross-validation
- clean: the same selection inside the pipeline

Expected: the leaky version scores well above 0.50 on pure noise and the clean
version scores about 0.50.

### 5. A two page report

`report.md`, maximum two pages, with these sections:

1. Dataset and split strategy: rows, features, class balance, which splitter and
   why.
2. Results table: every model plus the dummy, with mean and standard deviation for
   all three metrics.
3. One diagnostic figure: a comparison bar chart with error bars, an overfitting
   curve, or a 2D projection.
4. Leakage findings: the two numbers and one paragraph on why the bias happened.
5. Winner and takeaway: which model you would deploy and why, considering
   accuracy, variance, runtime, and interpretability.

## How to run

```bash
python bake_off.py          # prints the table, writes bake_off_results.json
python leakage_demo.py      # prints the leaky and clean scores
python check_project.py     # grades everything, prints PASS or FAIL per check
```

`check_project.py` imports your two scripts, calls their functions, and checks the
results. It does not care how you wrote them, only that they behave correctly. It
keeps going after a failure so one run shows everything left to do.

## Pass criteria

You pass when `python check_project.py` prints all checks as PASS. In detail:

- `load_data()` returns the expected data.
- `make_splitters()` returns a 5-fold outer and a 3-fold inner stratified splitter.
- `build_models()` returns at least five entries, one of them a dummy baseline, and
  every entry has a pipeline and a parameter grid.
- Every pipeline scales or transforms inside itself, and every tuned parameter
  uses the `step__parameter` form.
- `evaluate_models()` returns three metrics per model, each as a mean and a
  standard deviation, and the dummy lands near chance.
- The four real models beat the dummy clearly.
- `leakage_demo.py` shows inflation above 0.15 and a clean score near 0.50.
- `report.md` exists and contains the five required sections.

## Marking guide

If you are working through this alone, grade yourself with the same table your
checker uses:

| Level | What it looks like |
| :--- | :--- |
| Not yet | Preprocessing outside the pipeline, or a single train and test split |
| Passing | Nested CV, four models, dummy baseline, all metrics, leakage demo, report |
| Strong | Correct `GroupKFold` if groups exist, error bars in the figure, a clear reason for the winner, and a limitation you found yourself |

## Common ways this goes wrong

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Every model scores 1.000 | Selection or scaling fitted before the split | Everything inside the pipeline |
| Dummy scores 0.63 balanced accuracy | Labels are imbalanced and the dummy is not balanced | Check `balanced_accuracy_score`, not accuracy |
| `roc_auc` fails on the dummy | No `predict_proba` for the chosen strategy | Use `most_frequent`, or score the dummy separately |
| Report table differs from a rerun | Seeds not fixed | Fix every `random_state`, and record them |
| Runtime above ten minutes | Grid too large | Two values per parameter, five outer folds, three inner |
| Nested score far below `best_score_` | Normal, the search overfits its folds | Report the nested score |
| Many fits fail with a `FitFailedWarning` | Tuned L1 without a solver that supports it | Set `solver="liblinear"` in the logistic pipeline |

## What comes next

Phase 3 starts on real EEG: loading recordings, filtering them, cutting epochs, and
computing the features this project treated as given. Phase 4 comes back to this
exact protocol with covariance features and CSP, across subjects.

## Files in this folder

- `bake_off.py` the comparison script you complete
- `leakage_demo.py` the leakage demonstration you complete
- `report_template.md` the report skeleton, copy it to `report.md`
- `check_project.py` the grader, do not edit
