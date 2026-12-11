# L2.6: Pipelines and Tuning

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.6` | ~3 hours (1.5 hours reading, 1.5 hours hands-on)

**Topics:** `make_pipeline`, `ColumnTransformer`, `GridSearchCV`, `RandomizedSearchCV`, the double underscore naming rule, nested cross-validation
**Expected output:** `tuned_pipeline.py` printing nested cross-validation scores and the winning hyperparameters, and eight solved checks in `exercises.py`
**Requires:** [L2.5 Evaluation](../lecture-05-evaluation/notes.md). You need cross-validation, balanced accuracy, and the idea of a validation set.
**Next:** [L2.7 Data leakage](../lecture-07-data-leakage/notes.md)

## What this lecture is

Two tools that remove the manual steps from L2.5. A pipeline bundles preprocessing
and a model into one object, so cross-validation cannot scale the wrong data. A
search runs that pipeline over a grid of hyperparameters and reports the best one.
The lecture also covers the trap in that search: the best cross-validation score is
optimistic, because you chose the winner using that same score. Nested
cross-validation gives an estimate that is not biased that way. The output prints
both numbers so you can see how far apart they are.

## Why we do it now

Every lecture so far made you do the same dance: fit the scaler on the training
rows, transform the test rows, fit the model, remember the order. Under
cross-validation that dance happens inside a loop, and one slip leaks test data.
A pipeline makes the slip impossible, because the object is fitted as a unit.

Hyperparameter tuning is the next thing you will want, and it is where honest
evaluation quietly breaks. Doing both in one lecture is deliberate: the tool that
makes tuning easy is the same tool that keeps it honest.

## What you can do after this lecture

- Build a pipeline with scaling and a model in one object.
- Use `ColumnTransformer` when numeric and categorical columns need different
  preprocessing.
- Name any nested hyperparameter with the `stepname__parameter` form.
- Run a grid search and a randomized search, and choose between them.
- Explain why `grid.best_score_` is optimistic.
- Run nested cross-validation and report the outer score.

## Where it leads

L2.7 breaks these guards on purpose and measures the damage, which makes the rules
memorable. The Phase 2 project is a bake-off of four models, each tuned inside a
pipeline, scored with nested cross-validation. Phase 4 puts the CSP step inside
the pipeline too, so the whole EEG decoder is one object.

---

## Part 1: Pipelines

In L2.5 every fold needed this:

```python
X_train, X_test = X[train_idx], X[test_idx]
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
clf = LogisticRegression()
clf.fit(X_train_sc, y_train)
score = clf.score(X_test_sc, y_test)
```

Six lines, one of which is the leak, and it is the line people get wrong. A
pipeline reduces it to one object:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)

pipe.fit(X_train, y_train)
score = pipe.score(X_test, y_test)
```

`pipe.fit` fits the scaler on `X_train`, transforms it, fits the model on the
scaled data, and keeps both steps. `pipe.predict(X_test)` transforms with the
stored training statistics and then predicts. The scaler never sees the test rows,
and you never write the order by hand.

The step names come from the class names in lowercase: `standardscaler` and
`logisticregression`. You can rename them:

```python
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
```

### Why this matters more than it looks

The rule "fit on train, transform on test" has to hold inside every fold of every
search. In a nested loop that is dozens of iterations, each one a chance to leak.
The pipeline turns the rule into a property of the object. `cross_val_score`
splits, fits the whole pipeline on the training part, scores on the held-out part,
and repeats. There is no line of your code that could touch the validation rows.

### `ColumnTransformer` for mixed columns

Real tables mix types. Numbers get scaled, text gets one-hot encoded, and the two
need different treatment:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = ColumnTransformer(
    transformers=[
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         ["age", "snr"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["headset"]),
    ]
)

full_pipe = make_pipeline(preprocessor, LogisticRegression(max_iter=1000))
```

Each transformer receives only its columns, and everything is fitted on the
training rows. `handle_unknown="ignore"` means a category that appears only in the
test set becomes all zeros instead of raising an error, which is what you want in
production.

For EEG you usually have numbers only, so `ColumnTransformer` is less common. It
still shows up when you attach metadata: subject id, session, headset, amplifier
gain.

## Part 2: Naming a hyperparameter inside a pipeline

A pipeline is a chain, so a parameter name needs to say which step it belongs to.
The separator is a double underscore:

```text
stepname__parameter
```

```python
param_grid = {
    "svc__C": [0.1, 1.0, 10.0],
    "svc__gamma": ["scale", 0.01, 0.1],
}
```

With the default names, `svc` is the lowercase class name. If you renamed the step
to `clf`, the keys become `clf__C` and `clf__gamma`.

A single underscore does not work; it is part of the parameter name itself as in
`max_depth`. Get the name wrong and the search raises
`ValueError: Invalid parameter 'C' for estimator Pipeline`. That error is actually
helpful: it prints the valid names.

You can also set a step to a completely different estimator, which is how you
compare model families in one search:

```python
pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])

param_grid = [
    {"clf": [LogisticRegression(max_iter=1000)], "clf__C": [0.1, 1.0]},
    {"clf": [SVC()], "clf__C": [0.1, 1.0], "clf__gamma": ["scale"]},
]
```

Each dictionary in the list is a separate search space. This is how the Phase 2
project compares four model families in one loop.

## Part 3: Searching

### Grid search

Tries every combination. Fine when the grid is small:

```python
from sklearn.model_selection import GridSearchCV

grid = GridSearchCV(
    pipe,
    param_grid=param_grid,
    cv=5,
    scoring="balanced_accuracy",
    n_jobs=-1,
)
grid.fit(X_train, y_train)

print(grid.best_params_)
print(grid.best_score_)
```

Cost is `combinations * folds` fits. Nine combinations with 5 folds is 45 fits,
which is nothing for this dataset. Add a third parameter with 4 values and it is
108 fits, and the count grows multiplicatively.

After fitting, the object behaves like the best estimator: `grid.predict(X_test)`
uses the winning configuration, refitted on the whole training set.

### Randomized search

When the grid is large, sample from it instead:

```python
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "svc__C": loguniform(1e-2, 1e2),
    "svc__gamma": loguniform(1e-3, 1e1),
}

search = RandomizedSearchCV(
    pipe, param_dist, n_iter=30, cv=5,
    scoring="balanced_accuracy", random_state=42, n_jobs=-1,
)
```

Thirty samples from a continuous space usually beat a coarse grid of nine points,
at the same cost. `loguniform` is the right distribution for `C` and `gamma`,
because what matters is the order of magnitude, not the value: 0.1 to 1.0 is the
same step as 10 to 100.

### Which scoring string

| `scoring=` | Metric |
| :--- | :--- |
| `"accuracy"` | plain accuracy, misleading on imbalance |
| `"balanced_accuracy"` | mean recall per class, the safe default |
| `"roc_auc"` | needs `predict_proba` or `decision_function` |
| `"f1"` | harmonic mean of precision and recall |
| `"neg_mean_squared_error"` | regression, negated so higher is better |

Pass the metric you will report. Optimising accuracy and reporting kappa is how
papers end up with results nobody can reproduce.

## Part 4: Nested cross-validation

Here is the problem. `grid.best_score_` is the best of nine scores. The winner was
chosen because it happened to do well on these particular folds, partly by merit
and partly by luck. Reporting that maximum as if it were an unbiased estimate is
the same mistake as tuning on the test set, one level down.

Nested cross-validation fixes it with two loops:

```text
outer loop, 5 folds, for the estimate
  |
  +-- training part of the fold
        inner loop, 3 folds, grid search picks hyperparameters
  |
  +-- held-out part of the fold, scored once with the chosen hyperparameters
```

The outer held-out part is never used by the search. Every outer score comes from
a model that was tuned without seeing that fold.

In code, it is two lines, because a `GridSearchCV` object is itself an estimator:

```python
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="balanced_accuracy")
nested_scores = cross_val_score(grid, X, y, cv=outer_cv, scoring="balanced_accuracy")
```

That is 5 outer folds times 9 combinations times 3 inner folds: 135 fits for a
five-minute experiment.

### How big is the optimism

On big clean datasets, tiny. On small noisy ones, several percentage points, which
is the difference between publishable and not. On the breast cancer dataset below,
the two numbers happen to be close, and that is worth seeing too: the correction
is not always dramatic, it is always honest.

## Part 5: Lecture output, the tuned pipeline

Create `tuned_pipeline.py`:

```python
"""A tuned pipeline, and an honest estimate of what the tuning bought."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)

pipe = make_pipeline(StandardScaler(), SVC(random_state=42))
param_grid = {
    "svc__C": [0.1, 1.0, 10.0],
    "svc__gamma": ["scale", 0.01, 0.1],
}

inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipe, param_grid=param_grid, cv=inner_cv, scoring="balanced_accuracy", n_jobs=-1
)

nested_scores = cross_val_score(
    grid, X, y, cv=outer_cv, scoring="balanced_accuracy"
)
```

Then print the per-fold scores, the mean, and, for comparison, the inner score:

```python
print(f"Rows: {X.shape[0]}, features: {X.shape[1]}")
print(f"Grid combinations: {3 * 3} per inner fold")
print()
print("Outer fold scores (untouched by the search):")
for fold, score in enumerate(nested_scores, start=1):
    print(f"  fold {fold}: {score:.4f}")
print(
    f"Nested CV balanced accuracy: "
    f"{nested_scores.mean():.4f} +/- {nested_scores.std():.4f}"
)
print()

grid.fit(X, y)
print(f"Best inner CV score, for comparison: {grid.best_score_:.4f}")
print(f"Best hyperparameters: {grid.best_params_}")
```

Run it:

```bash
python tuned_pipeline.py
```

```text
Rows: 569, features: 30
Grid combinations: 9 per inner fold

Outer fold scores (untouched by the search):
  fold 1: 0.9930
  fold 2: 0.9394
  fold 3: 0.9762
  fold 4: 0.9931
  fold 5: 0.9762
Nested CV balanced accuracy: 0.9756 +/- 0.0196

Best inner CV score, for comparison: 0.9746
Best hyperparameters: {'svc__C': 10.0, 'svc__gamma': 0.01}
```

### Reading the output

The nested estimate is 0.9756 with a spread of 0.0196, and the inner best score is
0.9746. They are close, which is normal on a clean 569-row dataset with a strong
signal. The honest number is the outer one: 0.98 plus or minus 0.02.

Fold 2 is noticeably lower at 0.9394. That fold contains harder samples, and the
spread is telling you so. Report `0.98 +- 0.02, 5-fold nested CV`, not `0.98`.

The winning configuration is `C=10, gamma=0.01`, the second largest `C` in the grid
and the smallest `gamma`. On EEG-sized data, the search usually prefers stronger
regularisation, because there is little data to support a flexible boundary.

Note what the grid could not tell you: whether `C=30` would be better. It was never
tried. That is the limitation of a grid and the reason randomized search exists.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: Invalid parameter 'C'` | Missing the step prefix | Use `svc__C` |
| `ValueError: Invalid parameter 'svc__c'` | Wrong case, parameter names are case sensitive | Copy the name from the error message |
| Scores near 1.0 on everything | Leakage, or a duplicated dataset | Check the pipeline and the split |
| `best_score_` above every outer score | Selection bias, the normal reason for nested CV | Report the outer score |
| Search takes hours | Grid too large times folds times data | `RandomizedSearchCV`, fewer folds, `n_jobs=-1` |
| `roc_auc` fails inside the search | The model has no `predict_proba` | Use `decision_function` models with `"roc_auc"`, or pick another metric |
| Different best parameters on each run | Folds shuffle differently | Fix `random_state` everywhere |

## Part 7: Checkpoint

```text
[ ] You can explain what make_pipeline fits and in which order
[ ] You can build a ColumnTransformer for numeric plus categorical columns
[ ] You can name a nested parameter with the double underscore form
[ ] You can say what grid search costs in fits
[ ] You can explain why best_score_ is optimistic
[ ] You can describe the two loops of nested cross-validation
[ ] tuned_pipeline.py prints the output shown above
[ ] exercises.py prints 8/8 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and eight checks:

```bash
python exercises.py
```

1. **A leak-free pipeline.** Build `make_pipeline(StandardScaler(),
   LogisticRegression(max_iter=1000, random_state=42))` and score it with 5-fold
   stratified cross-validation. The mean must be above 0.94.
2. **Mixed columns.** Use `ColumnTransformer` to scale two numeric columns and
   one-hot encode one text column. The transformed output must have shape
   `(6, 4)`.
3. **A grid search.** Tune `svc__C` and `svc__gamma` through a pipeline and read
   `best_params_` and `best_score_`.
4. **Nested cross-validation.** Wrap a fresh `GridSearchCV` in an outer 5-fold
   `cross_val_score` and confirm five outer scores above 0.94 on average.

Two more with no automatic check:

- Replace the grid with `RandomizedSearchCV` over `loguniform(1e-2, 1e2)` for `C`
  and `loguniform(1e-3, 1e1)` for `gamma`, `n_iter=20`. Compare the nested score
  with the grid result and the time each one took.
- Add `"svc__kernel": ["linear", "rbf"]` to the grid. The linear kernel ignores
  `gamma`, which produces a harmless warning. Decide whether the extra dimension
  was worth it.

## Part 9: What comes next

L2.7 takes everything you just built and breaks it in four specific ways:
preprocessing outside the fold, feature selection before the split, random folds
across subjects, and shuffled time. Each break produces a fake accuracy number, and
the size of the lie is the lesson.
