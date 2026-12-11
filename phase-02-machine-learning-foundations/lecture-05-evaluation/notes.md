# L2.5: Evaluation

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.5` | ~3 hours (1.5 hours reading, 1.5 hours hands-on)

**Topics:** train, validation and test roles, why accuracy lies, balanced accuracy, ROC-AUC, Cohen's kappa, `LeaveOneGroupOut`
**Expected output:** `metrics_table.py` printing a four-metric comparison where a useless model looks good on accuracy, and nine solved checks in `exercises.py`
**Requires:** [L2.4 Trees, ensembles and SVM](../lecture-04-trees-ensembles-svm/notes.md), plus the train and test split from L2.2.
**Next:** [L2.6 Pipelines and tuning](../lecture-06-pipelines-and-tuning/notes.md)

## What this lecture is

How to measure a model without fooling yourself. Three ideas, all of them
practical: split the data into three roles instead of two, replace accuracy with
metrics that survive class imbalance, and keep rows from the same subject
together when you cross-validate. The output is a table where a model that
predicts one class for every row scores 89 percent accuracy, and three other
numbers show that it learned nothing.

## Why we do it now

You now have several models and no honest way to compare them. L2.2 to L2.4 used
accuracy on a balanced dataset, which was fine as a teaching device and useless
as a habit. BCI data is rarely balanced. P300 target detection is closer to one
target in five or one in ten. Seizure detection is far worse.

There is a second trap waiting: tuning against the test set. If you run twenty
configurations and report the best test score, that score is optimistic, because
you selected it on the same data you are reporting. This lecture fixes both
problems before L2.6 starts searching hyperparameters.

## What you can do after this lecture

- Explain the difference between a validation set and a test set, and why both
  exist.
- Compute balanced accuracy, ROC-AUC, and Cohen's kappa, and say what each one
  adds.
- Recognise a model that scores well on accuracy and badly on everything else.
- Read a kappa value and describe it in words.
- Use `LeaveOneGroupOut` so that no subject appears in both training and test
  data.
- Report a result the way a paper would: metric, mean, spread, and scheme.

## Where it leads

L2.6 nests the hyperparameter search inside cross-validation, which is this
lecture applied to tuning. L2.7 shows what happens when the grouping is ignored.
Phase 4 reports CSP results across subjects with exactly these metrics, and the
Phase 2 project requires a two-page report with them.

---

## Part 1: Three roles, not two

| Role | Purpose | Who touches it |
| :--- | :--- | :--- |
| Train | learn parameters inside `fit` | the model |
| Validation, or cross-validation | compare models, choose hyperparameters | you, repeatedly |
| Test | one final honest estimate | you, once, at the end |

Two roles are not enough. With a train and test split only, the moment you change
a hyperparameter because the test score was disappointing, the test set has
influenced the model. Report that score and it is no longer an estimate of
performance on new data. It is an estimate of performance on the test set you
tuned against, which is always a little too good.

The fix is a third role. You compare and tune on validation data, then touch the
test set once. If the final number is disappointing, you report it.

### Small datasets need cross-validation, not a fixed validation set

A fixed validation split of 20 percent on 288 trials removes 57 trials from
training. That hurts. Instead, split the training portion into K folds, train K
times, and use the average score:

```text
fold 1: train on folds 2..5, validate on fold 1
fold 2: train on folds 1,3,4,5, validate on fold 2
...
report the mean and the standard deviation of the K scores
```

`StratifiedKFold` keeps the class balance inside each fold. Use `shuffle=True`
with a fixed `random_state` so the folds are reproducible.

The spread matters as much as the mean. `0.82 +- 0.01` and `0.82 +- 0.12` are
different results, and the second one means the model is unreliable.

## Part 2: Why accuracy lies

Imagine 90 rows of class 0 and 10 rows of class 1. A model that always answers
class 0 scores 90 percent accuracy. It has learned nothing, and any report that
leads with 90 percent is misleading.

This matters in BCI in exactly the tasks people care about. Spelling with P300
means finding the few target flashes among many non-targets. A decoder that
always says "not a target" is 80 to 90 percent accurate and completely useless.

Three numbers expose it.

### Balanced accuracy

The average of recall per class:

```text
balanced accuracy = (recall_class0 + recall_class1) / 2
```

For the always-zero model: recall class 0 is 1.0, recall class 1 is 0.0, so
balanced accuracy is 0.50. That is what a coin flip looks like, and it is the
truth.

Use `balanced_accuracy_score(y_true, y_pred)`. It equals accuracy when the
classes are balanced, so it is a safe default.

### ROC-AUC

The area under the receiver operating characteristic curve. It measures how well
the model ranks positive rows above negative rows, over every possible threshold:

- 0.50 is random
- 1.00 is perfect ranking
- 0.90 means a random positive row scores above a random negative row 90 percent
  of the time

Pass probabilities, not hard labels:

```python
y_prob = model.predict_proba(X_test)[:, 1]   # right
auc = roc_auc_score(y_test, y_prob)

auc_wrong = roc_auc_score(y_test, model.predict(X_test))   # 0/1 only, loses information
```

A hard prediction gives you only one threshold. The whole point of ROC is the
sweep across thresholds, so it needs the continuous score.

### Cohen's kappa

Agreement corrected for chance:

```text
kappa = (observed agreement - chance agreement) / (1 - chance agreement)
```

- 0.0 means the model agrees with the truth exactly as often as random guessing
  with the same class rates
- 1.0 is perfect
- negative means worse than chance

Because chance agreement is estimated from the label distribution, kappa handles
imbalance automatically. It is the standard summary in BCI Competition reports,
and it works for more than two classes.

Rough bands people use: below 0.20 is slight, 0.21 to 0.40 fair, 0.41 to 0.60
moderate, 0.61 to 0.80 substantial, above 0.80 almost perfect.

### Which metric to report

| Situation | Report |
| :--- | :--- |
| Balanced classes | accuracy, plus kappa |
| Imbalanced classes | balanced accuracy, kappa, per-class recall |
| Ranking or thresholding matters | ROC-AUC |
| Comparing against published BCI work | kappa |

Report more than one. They fail in different ways, and a disagreement between
them is information.

## Part 3: Group-aware evaluation

Everything so far treats rows as independent. In BCI they are not. One subject
produces hundreds of trials, and those trials share that subject's skull, cap
placement, and session noise.

If you shuffle rows and split randomly, the same subject appears in both halves.
The model can learn that subject's quirks and score well on their other trials.
It looks accurate and it will fail on a new person.

`LeaveOneGroupOut` fixes this. Each fold holds out one entire group:

```python
from sklearn.model_selection import LeaveOneGroupOut

logo = LeaveOneGroupOut()
groups = np.repeat([0, 1, 2, 3], 50)   # four subjects, 50 trials each

for train_idx, test_idx in logo.split(X, y, groups=groups):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    ...
```

With four groups you get four folds. Each fold trains on three subjects and tests
on the one that was held out. Nothing from the test subject was seen during
training, not even a scaler mean.

That last point is easy to miss. The scaler must be fitted inside the fold:

```python
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
```

Fitting the scaler on all subjects first, then splitting by group, leaks a small
amount of information from the held-out subject into the scaler. It is a small
leak and it is still a leak. L2.6 makes the pipeline enforce the order, and L2.7
measures what leaks are worth.

### When to use which scheme

| Question you are asking | Scheme |
| :--- | :--- |
| Can the model learn this subject's pattern? | stratified K-fold within the subject |
| Can the model transfer to a new subject? | `LeaveOneGroupOut` on subjects |
| Can the model transfer to a new session? | group by session |
| Will it work on a brand new person tomorrow? | leave-one-subject-out, and be pessimistic |

Within-subject accuracy of 0.85 and cross-subject accuracy of 0.62 are both
normal, for the same pipeline, on the same dataset. The scheme is part of the
result, so always say which one you used.

## Part 4: Lecture output, the metrics table

Create `metrics_table.py`:

```python
"""Why raw accuracy lies on imbalanced data, and what to report instead."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=600,
    n_features=12,
    n_informative=5,
    weights=[0.90, 0.10],
    flip_y=0.02,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = {
    "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
    "LogisticRegression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    ),
}
```

Then the loop:

```python
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
print(f"Positive class in training: {y_train.mean():.1%}")
print(f"Positive class in test:     {y_test.mean():.1%}")
print()

header = f"{'Model':<20} | {'Acc':>6} | {'BalAcc':>6} | {'AUC':>6} | {'Kappa':>6}"
print(header)
print("-" * len(header))

rows = []
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    balanced = balanced_accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    kappa = cohen_kappa_score(y_test, y_pred)

    rows.append((name, accuracy, balanced, auc, kappa))
    print(f"{name:<20} | {accuracy:>6.3f} | {balanced:>6.3f} | {auc:>6.3f} | {kappa:>6.3f}")
```

Run it:

```bash
python metrics_table.py
```

```text
Training rows: 450, test rows: 150
Positive class in training: 11.1%
Positive class in test:     10.7%

Model                |    Acc | BalAcc |    AUC |  Kappa
--------------------------------------------------------
Dummy (majority)     |  0.893 |  0.500 |  0.500 |  0.000
LogisticRegression   |  0.867 |  0.870 |  0.943 |  0.514
RandomForest         |  0.973 |  0.875 |  0.955 |  0.843
```

### Reading the table

The dummy row is the whole lecture in one line. It scores 0.893 accuracy, which
is higher than logistic regression, and it is worthless. Its balanced accuracy is
0.500, its AUC is 0.500, and its kappa is 0.000. Three metrics agree that nothing
was learned.

Logistic regression scores 0.867 accuracy, below the dummy, and it is the useful
model: balanced accuracy 0.870, AUC 0.943, kappa 0.514. It finds most positive
cases at the cost of some false positives, which is what `class_weight="balanced"`
asks it to do.

The forest wins clearly, with kappa 0.843. That is the model to keep.

Notice that accuracy would have picked the wrong model, and it would have picked
it confidently.

### `class_weight="balanced"` is not free

It reweights the loss so mistakes on the rare class count more. Accuracy usually
drops, balanced accuracy rises. Which one you want depends on the cost of a false
negative versus a false positive, and that is a question about the application,
not about machine learning. In a P300 speller, missing a target means the letter
takes longer. In seizure detection, missing an event is dangerous. Decide the
cost first, then pick the metric.

## Part 5: Cross-subject numbers, an example

Running `LeaveOneGroupOut` with four synthetic groups, 50 rows each, and the
pipeline from Part 3 gives:

```text
fold 1 (group 0): 0.700
fold 2 (group 1): 0.703
fold 3 (group 2): 0.640
fold 4 (group 3): 0.763
mean: 0.701
```

Report it as `0.70 +- 0.05, leave-one-group-out, 4 groups`. The spread says the
third group was harder, and that is a real property of that group, not a bug.

If you had shuffled rows instead, the same data would give a higher mean,
probably 0.75 or more, because each fold would contain rows from every group. The
difference is not skill, it is the evaluation scheme. This is exactly what L2.7
demonstrates at a larger scale.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Accuracy high, kappa near zero | Class imbalance, model predicts the majority | Balanced accuracy, `class_weight` |
| `roc_auc_score` returns 0.5 always | Passed hard predictions instead of probabilities | Use `predict_proba(...)[:, 1]` |
| Cross-validated score much higher than the published one | Shuffled rows from the same subject | `LeaveOneGroupOut` on subjects |
| Score changes every run | Random folds | Set `random_state`, report the seed |
| Best model changes between runs | Differences are inside the noise | Report the spread, prefer the simpler model |
| Test score drops after tuning | It was tuned on the test set | Tune on validation folds only |
| `ValueError: Number of groups` | `groups` length does not match rows | Check the array before splitting |

## Part 7: Checkpoint

```text
[ ] You can name the three data roles and say who may touch the test set
[ ] You can explain why 0.89 accuracy can be a useless model
[ ] You can compute balanced accuracy by hand for a two-class case
[ ] You know which argument roc_auc_score needs, and why
[ ] You can read a kappa of 0.0 and one of 0.84 in words
[ ] You can explain why the scaler is fitted inside each fold
[ ] You can say when to use LeaveOneGroupOut
[ ] metrics_table.py prints the table shown above
[ ] exercises.py prints 9/9 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with three exercises and nine checks:

```bash
python exercises.py
```

1. **Expose the dummy.** Compute accuracy, balanced accuracy, and kappa for a
   model that predicts class 0 on 90 zeros and 10 ones. The expected values are
   0.90, 0.50, and 0.00, and they are the point of the exercise.
2. **A metrics helper.** Write `compute_metrics(y_true, y_pred, y_prob)` returning
   a dictionary with all four metrics. The checker uses a six-row example where
   the correct AUC is 1.0 and the correct balanced accuracy is 0.875.
3. **Leave one group out.** Write `logo_evaluate(X, y, groups)` that scales inside
   every fold, fits logistic regression, and returns one balanced accuracy per
   group. Four groups means four scores.

Two more with no automatic check:

- Add a `DummyClassifier(strategy="stratified")` to the table. Its accuracy is
  around 0.80, and its kappa is near zero. Explain why the two numbers disagree.
- Change `class_weight="balanced"` to `class_weight=None` on the logistic
  regression and rerun. Record accuracy, balanced accuracy, and kappa, and say
  which model you would ship for a screening task.

## Part 9: What comes next

L2.6 makes all of this mechanical. `Pipeline` guarantees that scaling happens
inside every fold, and `GridSearchCV` runs the search on the training folds and
scores on the validation folds, so the test set stays untouched. After that, L2.7
breaks the rules on purpose and measures the damage.
