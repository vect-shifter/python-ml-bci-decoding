# L2.2: The scikit-learn Pattern

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.2` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** the `fit` / `transform` / `predict` API, estimators versus transformers, `train_test_split`, `StandardScaler`, the fit-on-train-only rule
**Expected output:** `three_model_table.py` printing a train and test comparison for three models, and seven solved checks in `exercises.py`
**Requires:** [L2.1 What machine learning is](../lecture-01-what-ml-is/notes.md), NumPy arrays, and the Phase 0 virtual environment with `scikit-learn` installed.
**Next:** [L2.3 Linear and logistic regression](../lecture-03-linear-and-logistic-regression/notes.md)

## What this lecture is

One API, used by every model in the library. A scaler, a logistic regression, a
random forest, and a support vector machine all have the same three methods:
`fit`, `transform`, `predict`. This lecture shows that pattern on a real dataset,
and it shows the one rule that keeps the pattern honest: fit on the training data
only. The output is a table comparing three models on the same split.

## Why we do it now

Every remaining lecture in Phase 2 calls `fit` and `predict`. Learning the shape
once means the model lectures can focus on what each model assumes instead of
re-explaining the API. The Phase 2 project is a loop over models inside pipelines,
which is this lecture at a larger scale.

The fit-on-train-only rule is also the first defence against leakage, the failure
mode this phase is built around. Get the habit right now, while the dataset is
small and the mistake is easy to see.

## What you can do after this lecture

- Load a built-in dataset and split it with `train_test_split`.
- Explain what `fit`, `transform`, and `predict` each do, and which data each one
  is allowed to see.
- Scale features without leaking test statistics.
- Train and compare several models with the same loop.
- Look at train and test accuracy and decide whether a model generalises.

## Where it leads

L2.3 and L2.4 replace the three models with specific families and explain their
assumptions. L2.6 wraps the scaler and the model into one `Pipeline`, so the
fit-on-train-only rule is enforced by code instead of by memory. L2.7 measures
what happens when the rule is broken.

---

## Part 1: One interface for everything

scikit-learn is popular because almost every object behaves the same way.

| Method | What it does | Which data it may see |
| :--- | :--- | :--- |
| `fit(X, y)` or `fit(X)` | learns parameters or statistics | training data only |
| `transform(X)` | applies what was learned, returns a new array | train, validation, test |
| `predict(X)` | returns a class or a number | train, validation, test |

There are two kinds of objects:

- **Transformers** learn a preprocessing step. They implement `fit` and
  `transform`. Examples: `StandardScaler`, `PCA`, `SimpleImputer`.
- **Estimators** learn a prediction rule. They implement `fit` and `predict`, and
  often `predict_proba`. Examples: `LogisticRegression`,
  `RandomForestClassifier`, `SVC`.

`fit_transform(X)` is a shortcut for `fit(X).transform(X)`. It is convenient and
it is also the easiest way to leak test data, because it fits and transforms in
one call. Use it on the training set only. On the test set, call `transform`.

### What "fit" actually stores

After `scaler.fit(X_train)`, the scaler holds two numbers per feature: the mean
and the standard deviation of the training data.

```python
scaler.mean_          # array of 30 means, one per feature
scaler.scale_         # array of 30 standard deviations
```

After `model.fit(X_train, y_train)`, a logistic regression holds one weight per
feature plus an intercept. A random forest holds hundreds of small decision trees.
The objects are different; the method is the same.

## Part 2: Split before anything else

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

`load_breast_cancer` returns 569 rows and 30 features. Each row describes a cell
nucleus, and the label is malignant or benign.

Three arguments matter:

- `test_size=0.2` keeps 20 percent of the rows for the final test, 114 rows here.
  The other 455 rows are for training.
- `random_state=42` fixes the shuffle. Without it, every run gives a different
  split, and two results cannot be compared.
- `stratify=y` keeps the class ratio in both halves. The dataset is 63 percent
  one class; without stratification, a small test set can accidentally contain
  almost one class and the score becomes noise.

The split happens before scaling, before feature selection, and before any
inspection of the test set. Everything that learns from data goes after this line.

## Part 3: Scaling, and the rule that matters

Features are measured in different units. In this dataset, mean radius is around
14 and mean area is around 650. A distance-based model such as k-nearest
neighbours or an RBF support vector machine adds up squared differences, so the
area column dominates the radius column even if radius is more informative.

`StandardScaler` fixes that by centring and scaling each column:

```text
z = (x - mean_train) / std_train
```

After scaling, every column has mean 0 and standard deviation 1, so no column wins
by having larger numbers.

### The correct sequence

```python
scaler = StandardScaler()

X_train_sc = scaler.fit_transform(X_train)   # learn and apply on train
X_test_sc = scaler.transform(X_test)         # apply the train statistics
```

### The leaky sequence

```python
X_sc = StandardScaler().fit_transform(X)     # WRONG: sees the test rows
X_train_sc, X_test_sc, y_train, y_test = train_test_split(X_sc, y, ...)
```

The second version computes the mean and standard deviation over all 569 rows,
including the 114 rows that will be used for testing. The test set has influenced
the scaling of the training set. The effect here is small, because the dataset is
large; on a small EEG dataset it is large enough to change the conclusion.

There is also a practical argument. In a real BCI, the decoder may receive one
trial at a time. You cannot compute a reliable mean from a single trial, so the
scaler must carry the training statistics with it. That is exactly what
`transform` does.

### Why the scaler is not optional for some models

| Model | Sensitive to scale | Reason |
| :--- | :--- | :--- |
| Logistic regression (with regularisation) | Yes | The penalty treats all weights equally |
| SVM with RBF kernel | Yes | Distances between points |
| k-nearest neighbours | Yes | Distances between points |
| Decision tree | No | Splits one feature at a time |
| Random forest | No | Same reason |

Scaling a tree does not hurt, but it does not help either. Scaling a support
vector machine can change accuracy by tens of percentage points.

## Part 4: Lecture output, the three-model table

Create `three_model_table.py`:

```python
"""Three models, same fit and predict pattern."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Samples: {X.shape[0]}, features: {X.shape[1]}")
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
print(f"Positive class: {y.mean():.0%} of all rows")
print()

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", random_state=42),
}

print(f"{'Model':<22} | {'Train Acc':>9} | {'Test Acc':>9}")
print("-" * 46)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train_sc))
    test_acc = accuracy_score(y_test, model.predict(X_test_sc))
    print(f"{name:<22} | {train_acc:>9.4f} | {test_acc:>9.4f}")
```

Run it:

```bash
python three_model_table.py
```

```text
Samples: 569, features: 30
Training rows: 455, test rows: 114
Positive class: 63% of all rows

Model                  | Train Acc |  Test Acc
----------------------------------------------
LogisticRegression     |    0.9890 |    0.9825
RandomForest           |    1.0000 |    0.9561
SVM (RBF)              |    0.9824 |    0.9825
```

### Reading the table

- **LogisticRegression** scores 0.989 on training rows and 0.983 on unseen rows.
  The gap is 0.007, which is a model that generalises.
- **RandomForest** scores a perfect 1.000 on training data and 0.956 on test data.
  A random forest with enough trees can memorise every training row. The gap of
  0.044 is the first sign of overfitting in this course. It still generalises
  reasonably here, but the gap is the number to watch, not the 1.000.
- **SVM** matches logistic regression on this dataset. On EEG-sized datasets it
  often wins, because the boundary is not linear.

Every model went through the same three calls: `fit`, then `predict` twice, one
for each split. That loop is the reason scikit-learn is worth learning before any
individual algorithm.

### `accuracy_score` is not enough in general

Accuracy counts correct predictions divided by all predictions. It hides class
imbalance: a model that always predicts the majority class scores 63 percent on
this dataset and has learned nothing. L2.5 replaces accuracy with balanced
accuracy, ROC-AUC, and Cohen's kappa. For now the classes are close enough to
balanced that accuracy is readable.

## Part 5: The same pattern as a pipeline

Once preprocessing and a model are both objects with `fit` and `transform`, they
can be chained:

```python
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))
```

The pipeline fits the scaler on the training rows, transforms them, fits the
model, and stores both steps. When you call `pipe.predict(X_test)`, it runs
`transform` and then `predict`, using the training statistics. You cannot
accidentally fit the scaler on the test set, because you never call the scaler
directly.

This is also what makes cross-validation safe: inside each fold, the pipeline is
fitted again on that fold's training rows. L2.6 builds on this, and the Phase 2
project requires it.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `TypeError: fit() missing 1 required positional argument: 'y'` | Called `fit(X)` on a supervised estimator | Pass `y` as well |
| `ValueError: Found input variables with inconsistent numbers of samples` | `X` and `y` lengths differ | Check the split, check filtering |
| Test accuracy much higher than expected | Scaled or selected features before the split | Move preprocessing after the split |
| Same model gives a different score each run | No `random_state` | Set a seed |
| `NotFittedError` | Called `predict` before `fit` | Fit first |
| One class missing from the test set | Split without `stratify` | Use `stratify=y` |
| `ConvergenceWarning` from logistic regression | Too few iterations, or unscaled features | Scale, raise `max_iter` |

## Part 7: Checkpoint

```text
[ ] You can describe fit, transform and predict in one sentence each
[ ] You know which method may see the test set, and which may not
[ ] You can explain why the split happens before scaling
[ ] You can name three models that need scaling and two that do not
[ ] You can read a train and test table and spot the overfitting gap
[ ] three_model_table.py prints the output shown above
[ ] exercises.py prints 7/7 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and seven checks:

```bash
python exercises.py
```

1. **Split.** Use `train_test_split` with `test_size=0.2`, `random_state=42`, and
   `stratify=y`. The training set must have 455 rows and the test set 114.
2. **Scale.** Fit `StandardScaler` on `X_train` only, transform both halves, and
   confirm the scaler's means match the training means.
3. **Fit and predict.** Train `LogisticRegression(max_iter=1000,
   random_state=42)` and compute test accuracy.
4. **Comparison loop.** Write `evaluate_models(...)` that fits each model and
   returns a dictionary of train and test accuracy.

Two more with no automatic check:

- Remove `stratify=y` and print the class counts in each half. Run it a few times
  with different seeds and describe how the test set changes.
- Swap `StandardScaler` for `MinMaxScaler` and compare test accuracy. Neither is
  always better; the point is that preprocessing is a choice.

## Part 9: What comes next

L2.3 opens the first model. You will see what logistic regression is fitting, why
the `C` parameter controls regularisation, and how the decision boundary changes
as `C` moves. The `fit` and `predict` calls stay exactly the same.
