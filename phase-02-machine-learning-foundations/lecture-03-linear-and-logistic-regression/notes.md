# L2.3: Linear and Logistic Regression

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.3` | ~2.5 hours (1.5 hours reading, 1 hour hands-on)

**Topics:** weights and bias, linear regression, sigmoid, decision boundaries, L1 and L2 regularisation, the `C` parameter
**Expected output:** `boundary_plots.py` saving a three-panel decision boundary figure, and eight solved checks in `exercises.py`
**Requires:** [L2.2 The scikit-learn pattern](../lecture-02-scikit-learn-pattern/notes.md). You need `fit`, `predict`, and scaling on the training set only.
**Next:** [L2.4 Trees, ensembles and SVM](../lecture-04-trees-ensembles-svm/notes.md)

## What this lecture is

Two models that share one idea. Linear regression predicts a number by taking a
weighted sum of the inputs. Logistic regression takes the same weighted sum and
squeezes it through a sigmoid, which turns it into a probability for
classification. The lecture also covers regularisation, the setting that stops
the weights from growing until the model memorises noise. The output is a figure
showing how the decision boundary changes as that setting moves.

## Why we do it now

Logistic regression is the model you will use most often in this course. The
tangent space pipeline in Phase 4 ends with logistic regression, and it is the
baseline that deep models have to beat. Understanding its weights, its boundary,
and its `C` parameter makes those later results readable.

Regularisation is also the first tool against overfitting. L2.1 described the
problem; this lecture shows the knob that controls it. The knob is small, the
direction is easy to get backwards, and a wrong setting is silent.

## What you can do after this lecture

- Write the linear regression formula and name each part.
- Explain why a linear output is a poor probability, and what the sigmoid fixes.
- Read `coef_` and `intercept_` and say what they mean in the data's units.
- Draw the decision boundary for a two-feature classifier in your head.
- Choose between L1 and L2 regularisation for a given problem.
- Explain why small `C` means strong regularisation.

## Where it leads

L2.4 adds non-linear models: trees and kernel SVMs. L2.5 evaluates all of them
honestly. In Phase 4, covariance matrices are mapped to the tangent space and a
logistic regression is trained on the result, which is still one of the strongest
classical BCI pipelines.

---

## Part 1: Linear regression

Linear regression predicts a number with a weighted sum:

```text
y_hat = w1 * x1 + w2 * x2 + ... + wn * xn + b
```

- `w` is the weight vector, stored in `model.coef_`. A weight says how much the
  prediction moves when that feature moves by one unit, with the other features
  held fixed.
- `b` is the bias or intercept, stored in `model.intercept_`. It is the prediction
  when every feature is zero.
- Training chooses `w` and `b` to minimise mean squared error on the training
  rows.

```python
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.fit(X_train, y_train)

print(reg.coef_)         # one weight per feature
print(reg.intercept_)    # one number
```

### A one-feature example

If the data follows `y = 3x + 2`, the fitted weight should be close to 3 and the
intercept close to 2:

```python
import numpy as np

X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
y = np.array([2.0, 5.0, 8.0, 11.0, 14.0])

reg = LinearRegression().fit(X, y)
print(reg.coef_[0])      # 3.0
print(reg.intercept_)    # 2.0
```

That is worth running once. A model that recovers the numbers you used to build
the data is the easiest possible check that the API and the data shapes are
correct.

### Why not use it for classification

A linear model outputs any real number: -500, 0.3, 1200. A probability has to stay
between 0 and 1. An outlier far from the boundary can also pull the line away from
the class split, because squared error grows with distance. So classification
needs a different output layer, even when the underlying score is linear.

## Part 2: Logistic regression

Logistic regression keeps the linear score and passes it through a sigmoid:

```text
z = w . x + b
probability = 1 / (1 + exp(-z))
```

Properties of the sigmoid:

| `z` | sigmoid(`z`) | Meaning |
| :--- | :--- | :--- |
| -10 | about 0.00005 | confidently class 0 |
| -1 | 0.27 | leaning class 0 |
| 0 | 0.50 | exactly on the boundary |
| 1 | 0.73 | leaning class 1 |
| 10 | about 0.99995 | confidently class 1 |

The output is a probability, and `predict` turns it into a class with a threshold
of 0.5 by default:

```python
probs = clf.predict_proba(X_test)[:, 1]   # column 1 is P(class 1)
preds = clf.predict(X_test)               # threshold 0.5
```

`predict_proba` returns two columns, one probability per class, and they add to 1.
Taking `[:, 1]` keeps the positive class. For more than two classes there is one
column per class.

### The name is misleading

Logistic regression is a classification model. The name survives from statistics,
where the model is written as a regression on the log-odds:

```text
log(p / (1 - p)) = w . x + b
```

You do not need the log-odds form to use the model, but it explains why the
weights are additive and why the boundary is linear.

### Why this is a strong baseline for EEG

The boundary is a straight line in feature space. On 288 trials with 22 channels,
a flexible model has plenty of room to memorise noise, and a linear model does
not. That is why tangent space plus logistic regression is competitive in Phase 4
and why the deep models in Phase 5 have to be compared against it, not against a
straw man.

## Part 3: Decision boundaries

The decision boundary is the set of points where the score is zero and the
probability is 0.5:

```text
w . x + b = 0
```

With two features, that equation is a line. With three features, it is a plane.
With more, it is a hyperplane. The weights decide the direction of the boundary,
and the bias decides how far it sits from the origin.

To draw a boundary for any classifier, scikit-learn provides
`DecisionBoundaryDisplay`. It evaluates the model on a grid of points and colours
each point by the predicted probability. You do not need to derive the line
yourself.

```python
from sklearn.inspection import DecisionBoundaryDisplay

DecisionBoundaryDisplay.from_estimator(
    clf, X_train, response_method="predict_proba", alpha=0.3
)
```

The boundary is where the colour changes. A model with a curved, jagged boundary
is fitting details of the training points. A linear model cannot produce a curve,
which is both its limitation and its protection.

## Part 4: Regularisation and the `C` parameter

With many features and few samples, a linear model can still overfit by assigning
large positive and negative weights that cancel out on most points. Regularisation
adds a penalty for large weights:

```text
total loss = prediction error + penalty on weight size
```

Two penalties dominate:

| Type | Penalty | Effect | Use when |
| :--- | :--- | :--- | :--- |
| L2 (ridge) | sum of squared weights | shrinks all weights smoothly toward zero | default; many features contribute a little |
| L1 (lasso) | sum of absolute weights | pushes unimportant weights to exactly zero | many features are noise and you want a sparse model |

L1 produces exact zeros because its penalty has a corner at zero; the optimiser
can land on that corner and stay. L2 is smooth and almost never reaches exactly
zero. In EEG, L1 on band-power features can tell you which bands survived.

### `C` is the inverse of strength

In scikit-learn:

```text
C = 1 / lambda
```

where lambda is the regularisation strength. So:

- **Small `C`, strong penalty.** Weights are kept small, the boundary is simple,
  training accuracy may drop.
- **Large `C`, weak penalty.** The model is free to fit the training data closely,
  and can overfit.

This is the opposite of what most people expect, so write it down:

```text
C = 0.01  -> strong regularisation
C = 1.0   -> default
C = 100   -> weak regularisation
```

If accuracy on training data is much higher than on test data, lower `C`. If both
are low, the model may be underfitting; raise `C` or add better features.

In scikit-learn 1.9, the default penalty is L2 and the `penalty` argument is
deprecated. For L1, set `l1_ratio=1.0` and use a solver that supports it, for
example `solver="liblinear"`. You may still see `penalty="l1"` in older tutorials;
it works but prints a deprecation warning on the pinned version. The exercises use
the current form.

## Part 5: Lecture output, the boundary figure

Create `boundary_plots.py`:

```python
"""How the logistic regression boundary changes with C."""

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=200,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    class_sep=1.1,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

c_values = [0.01, 1.0, 100.0]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, c_val in zip(axes, c_values):
    clf = LogisticRegression(C=c_val, random_state=42)
    clf.fit(X_train_sc, y_train)

    train_acc = clf.score(X_train_sc, y_train)
    test_acc = clf.score(X_test_sc, y_test)
    weight_norm = (clf.coef_ ** 2).sum() ** 0.5

    DecisionBoundaryDisplay.from_estimator(
        clf, X_train_sc, ax=ax, response_method="predict_proba", alpha=0.3
    )
    ax.scatter(X_train_sc[:, 0], X_train_sc[:, 1], c=y_train, edgecolors="k", s=25)
    ax.set_title(
        f"C = {c_val}\n"
        f"train {train_acc:.2f} | test {test_acc:.2f}\n"
        f"||w|| = {weight_norm:.2f}"
    )

plt.tight_layout()
plt.savefig("decision_boundaries.png", dpi=150)
print("Saved decision_boundaries.png")
print("C values, weight norms, and test accuracy:")
```

Finish the file by printing the numbers:

```python
for c_val in c_values:
    clf = LogisticRegression(C=c_val, random_state=42).fit(X_train_sc, y_train)
    weight_norm = (clf.coef_ ** 2).sum() ** 0.5
    print(f"  C={c_val:<6} ||w||={weight_norm:5.2f}  test={clf.score(X_test_sc, y_test):.3f}")
```

Run it:

```bash
python boundary_plots.py
```

The figure is written to `decision_boundaries.png` in the lecture folder. The
terminal shows the weight norm and test accuracy for each `C`. One run with seed
42 gives:

```text
C=0.01   ||w||= 0.37  test=0.900
C=1.0    ||w||= 2.45  test=0.883
C=100.0  ||w||= 2.91  test=0.883
```

The weight norm grows with `C`, as expected. Test accuracy does not improve, which
is the useful lesson: a more flexible fit is not automatically a better model.

### Reading the figure

- The three panels differ only in `C`.
- As `C` grows, the weight norm grows, and the boundary tilts to fit individual
  training points more closely.
- The test accuracy does not always improve. A boundary that fits the training
  points better can generalise worse.
- With a well-separated 2D dataset, all three values may score similarly. That is
  normal. The point is the mechanism, not a dramatic difference on this toy data.

If you want to see overfitting clearly, add noise to the labels with
`make_classification(flip_y=0.25)` and rerun. Large `C` will start to fit the
flipped labels, and test accuracy will fall.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Small `C` gives worse training accuracy | Strong regularisation | Expected; check test accuracy before changing |
| `l1_ratio=1` raises an error | Solver does not support L1 | Use `solver="liblinear"` or `saga` |
| Weights are huge | Forgot to scale | Scale features first |
| `predict_proba` shape confusion | Took both columns | Use `[:, 1]` for binary |
| Accuracy 0.5 with two classes | Boundary not fitted, or wrong column | Check `fit`, check `coef_` |
| Convergence warning | Unscaled data, or `max_iter` too low | Scale, raise `max_iter` |
| L1 gives no exact zeros | `C` is large, penalty is weak | Lower `C` |

## Part 7: Checkpoint

```text
[ ] You can write y_hat = w.x + b and say what w and b mean
[ ] You can explain why a linear output is not a probability
[ ] You know the shape of predict_proba output and which column to keep
[ ] You can say what happens to the boundary as C grows
[ ] You know that small C means strong regularisation
[ ] You can pick L1 when you want exact zero weights
[ ] boundary_plots.py saves the figure and prints the weight norms
[ ] exercises.py prints 8/8 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with five exercises and eight checks:

```bash
python exercises.py
```

1. **Sigmoid.** Implement `sigmoid(z)` with `np.exp`; `sigmoid(0)` must be 0.5.
2. **Recover a line.** Fit `LinearRegression` on data from `y = 3x + 2` and
   extract the slope and intercept.
3. **Regularisation strength.** Fit logistic regressions with `C=0.01` and
   `C=100.0` and compare their weight norms.
4. **L1 sparsity.** Fit with `l1_ratio=1.0`, `solver="liblinear"`, `C=0.1` and
   count the weights that became exactly zero.
5. **Threshold.** Write `predict_with_threshold(model, X, threshold)` using
   `predict_proba`.

Two more with no automatic check:

- Rerun `boundary_plots.py` with `flip_y=0.25` inside `make_classification`.
  Describe what changes between `C=0.01` and `C=100`.
- Print the largest five weights from the L1 model and the features they belong
  to. Notice that L1 kept only a few.

## Part 9: What comes next

L2.4 covers models that are not linear: decision trees, random forests, gradient
boosting, and support vector machines with an RBF kernel. Those models trade the
simple boundary for flexibility, and the same train-versus-test question decides
whether the trade was worth it.
