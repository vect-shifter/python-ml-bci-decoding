# Classification Bake-Off: report

**Name:** your name
**Date:** the date you ran the code
**Dataset:** breast cancer, 569 rows, 30 features, 63 percent positive

## 1. Dataset and split strategy

Replace this paragraph with the size of your dataset, the number of features, the
class balance, and which splitter you used. Say why: stratified 5-fold because the
rows are independent and the classes are unbalanced, or grouped by subject because
several rows come from the same person.

## 2. Nested cross-validation results

| Model | Balanced accuracy | ROC-AUC | Cohen's kappa |
| :--- | :--- | :--- | :--- |
| Dummy, most frequent | fill in | fill in | fill in |
| Logistic regression | fill in | fill in | fill in |
| SVM, RBF kernel | fill in | fill in | fill in |
| Random forest | fill in | fill in | fill in |
| Gradient boosting | fill in | fill in | fill in |

Every cell is `mean +/- std` across the five outer folds. Say which numbers came
from `bake_off_results.json`.

## 3. Diagnostic figure

Put one figure here, or name the file you saved. A bar chart of balanced accuracy
per model with error bars is the simplest useful one. One sentence on what it
shows.

## 4. Leakage demonstration

Report the two numbers from `leakage_demo.py`: the leaky score, the clean score,
and the difference in percentage points. Then one paragraph on why the leaky
version scored high: the feature selector saw the labels of the rows that were
later used for testing, so the columns it kept already encoded those labels.

## 5. Winner and takeaway

Name the model you would deploy and give three reasons. Mention accuracy,
variation across folds, runtime, and whether you can explain the model to a
clinician. Then one limitation of your own study, for example that 569 rows is
small, or that a single random split would not have caught a subject effect.
