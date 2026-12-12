# L2.4: Trees, Ensembles and SVM

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.4` | ~3 hours (1.5 hours reading, 1.5 hours hands-on)

**Topics:** decision trees, `max_depth` versus overfitting, random forests, gradient boosting, SVM margins, the RBF kernel, `gamma`
**Expected output:** `overfitting_curve.py` saving a depth-versus-accuracy figure and printing a table, and seven solved checks in `exercises.py`
**Requires:** [L2.3 Linear and logistic regression](../lecture-03-linear-and-logistic-regression/notes.md). You need `fit`, `predict`, and scaling on the training set only.
**Next:** [L2.5 Evaluation](../lecture-05-evaluation/notes.md)

## What this lecture is

Four model families that are not a straight line. A decision tree splits the
data with threshold questions. A random forest averages many trees. Gradient
boosting builds trees one after another, each one fixing the mistakes of the
last. A support vector machine draws the widest possible street between the
classes, and with an RBF kernel that street can curve. The lecture shows when
each one wins and what each one costs. The output is a figure where training
accuracy climbs to 100 percent while test accuracy peaks and falls.

## Why we do it now

Linear models are the baseline, not the ceiling. On tabular features, forests and
boosted trees are usually the strongest models with almost no tuning, and they
are the models people reach for first on EEG band-power features. SVM with an
RBF kernel is standard in BCI papers, so you will meet it in every benchmark
comparison.

There is a second reason. This lecture is where overfitting stops being a word
and becomes a curve on your screen. One parameter, `max_depth`, moves the model
from 72 percent training accuracy to 100 percent while test accuracy does nothing
useful. Once you have seen that, you stop trusting a high training score.

## What you can do after this lecture

- Explain how a decision tree makes a prediction, and why it needs no scaling.
- Use `max_depth` and `min_samples_leaf` to control tree overfitting.
- Say why a random forest is more stable than one tree.
- Describe how boosting differs from bagging in one sentence.
- Explain what the margin is, and what support vectors are.
- Choose `C` and `gamma` for an RBF SVM and predict which way the boundary moves.
- Pick a sensible starting model for a new dataset with a reason, not a guess.

## Where it leads

L2.5 evaluates all of these honestly, with metrics that are not accuracy. L2.6
puts them inside pipelines and searches their hyperparameters properly. Phase 4
compares CSP features with an SVM against covariance features with logistic
regression, which is exactly the trade this lecture describes. Phase 5 compares
all of them against a small neural network.

---

## Part 1: Decision trees

A decision tree asks one yes or no question at a time:

```text
Is feature_4 <= 0.62?
  yes -> Is feature_9 <= -0.31?
           yes -> class 0
           no  -> class 1
  no  -> Is feature_1 <= 1.05?
           yes -> class 1
           no  -> class 0
```

Each internal node is a threshold on one feature. Each leaf holds a class. To
predict, a sample walks down the tree and takes the label of the leaf it lands in.

Training chooses the questions. It looks for the split that makes the two
resulting groups as pure as possible, measured by Gini impurity or entropy, and
it repeats that greedily at every node.

```python
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)
```

### Trees do not need scaling

A split is a comparison: `feature_4 <= 0.62`. Whether the column is measured in
metres or millimetres, some threshold separates the same two groups. So
`StandardScaler` changes nothing except the numbers printed in the tree. That is
why the table later says "no" for trees and "yes" for SVM.

### The catch: an unconstrained tree memorises

If you let it grow, the tree keeps splitting until every training row is alone in
its own leaf. Training accuracy becomes exactly 100 percent, and every leaf is a
memorised sample rather than a rule. New data lands in the wrong leaf and the
score falls.

```python
sweep = DecisionTreeClassifier(max_depth=None, random_state=42)
sweep.fit(X_train, y_train)
print(sweep.score(X_train, y_train))   # 1.000, always
print(sweep.get_depth())               # how many splits it used
```

Two hyperparameters keep it in check:

| Hyperparameter | Effect | Typical start |
| :--- | :--- | :--- |
| `max_depth` | hard limit on how many questions deep | 3 to 8 |
| `min_samples_leaf` | every leaf must cover at least this many rows | 5 to 20 |
| `min_samples_split` | a node must have this many rows to split at all | 10 |

## Part 2: Two ways to combine trees

One tree is unstable. Move three training rows and the root split can change,
which rewrites everything below it. Ensembles fix that by combining many trees.

### Random forest: many trees in parallel

A random forest trains hundreds of trees independently and lets them vote. Each
tree sees a random sample of rows with replacement, a bootstrap sample, and at
each split it may only choose from a random subset of features.

The randomness decorrelates the trees. Averaging many uncorrelated noisy
predictions cancels much of the noise, so a forest generalises better than any of
its members while still being nearly as accurate on training data.

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
```

What actually matters:

- `n_estimators` more trees means smoother and slower, with diminishing returns
  after a few hundred.
- `max_depth` the forest is fairly forgiving, but limiting depth still helps on
  small noisy data.
- `class_weight="balanced"` handles imbalanced classes.

A forest also gives you feature importance, which is a quick way to see which
columns the model uses. It is not a proof of causality, and correlated features
split the importance between them.

### Gradient boosting: trees in sequence

Boosting builds trees one at a time. The first tree is a rough model. The second
tree is trained on the errors the first one made. The third fixes what is left,
and so on. Each tree is usually shallow, `max_depth=3`, because it only has to
correct a small residual.

```python
from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(
    n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
)
gb.fit(X_train, y_train)
```

`learning_rate` decides how much each tree is allowed to contribute. A small rate
with many trees usually generalises best and costs the most time. A large rate
trains fast and overfits sooner.

| | Bagging, random forest | Boosting, gradient boosting |
| :--- | :--- | :--- |
| Trees trained | in parallel, independent | in sequence, each depends on the last |
| Each tree is | deep and weak on its own | shallow and focused on leftover error |
| Main risk | underfitting with too few trees | overfitting with too many trees |
| Behaviour on noise | tolerant | sensitive |

## Part 3: Support vector machines

### The margin idea

If two classes can be separated by a straight line, there are infinitely many
lines that do it. An SVM picks the one that leaves the widest empty street
between the classes. That street is the margin, and its width is
`2 / ||w||`.

Only the points that touch the edge of the street decide where it sits. Those
points are the support vectors. Move a point from the middle of a class and
nothing changes; move a support vector and the whole boundary shifts.

### Slack: when the data is not clean

Real data has overlap, so the strict version cannot separate it. The model gets a
`C` parameter that controls how much it is allowed to violate the margin:

- **Large `C`**: violations are expensive, so the model bends to classify every
  training point correctly. Narrow margin, high variance, overfitting risk.
- **Small `C`**: violations are cheap, so the model accepts some mistakes in
  exchange for a wide, simple street. More bias, less variance.

Same direction as logistic regression: `C` is the inverse of regularisation
strength. Small `C` means a simpler model.

### The RBF kernel

Most data is not linearly separable. The kernel trick computes dot products in a
higher dimensional space without ever building that space explicitly. With
`kernel="rbf"` the model effectively measures distance from each support vector,
so the boundary can curve around clusters.

```python
from sklearn.svm import SVC

svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
svm.fit(X_train_sc, y_train)
```

`gamma` controls how far the influence of one training point reaches:

| `gamma` | Influence of one point | Boundary | Risk |
| :--- | :--- | :--- | :--- |
| very small | reaches far, almost linear | smooth, nearly straight | underfitting |
| `"scale"` | 1 / (n_features * X.var()), the default | balanced | usually fine |
| very large | reaches only the nearest points | tight islands around single samples | heavy overfitting |

Two rules for SVMs:

1. **Always scale first.** The kernel is built on distances, so an unscaled column
   with large numbers dominates every distance.
2. **Tune `C` and `gamma` together.** They interact: a large `gamma` with a small
   `C` can behave like a moderate setting.

### One picture to remember

```
linear kernel           rbf kernel, small gamma      rbf kernel, large gamma
   \                       ,-''-.                        ( )  ( )
    \                     /      \                     ( o )( o )
     \                   |  o  o  |                     ( )  ( )
------+------            \  o  o /                     irregular blobs
```

The left boundary is a line, the middle is a smooth curve, and the right one is
memorisation.

## Part 4: Which model, and when

| Model | Needs scaling | Main overfitting risk | Key hyperparameters |
| :--- | :---: | :--- | :--- |
| Decision tree | no | very high, memorises if deep | `max_depth`, `min_samples_leaf` |
| Random forest | no | low to moderate | `n_estimators`, `max_depth`, `max_features` |
| Gradient boosting | no | moderate on small noisy data | `n_estimators`, `learning_rate`, `max_depth` |
| SVM, RBF kernel | **yes** | high if `C` or `gamma` is large | `C`, `gamma`, `kernel` |

For a brand new tabular dataset, a sensible order is:

1. Logistic regression, so you have an honest baseline.
2. Random forest, which is hard to break.
3. Gradient boosting or SVM, if the first two are not enough.
4. Only then something complicated.

On EEG with a few hundred trials, keep the models simple. A forest with unlimited
depth on 288 trials is a memorisation machine. An SVM with `C=1` and
`gamma="scale"` on scaled band-power features is a reasonable first attempt, and
it is what Phase 4 builds on.

## Part 5: Lecture output, the overfitting curve

Create `overfitting_curve.py`:

```python
"""How decision tree depth trades training accuracy for generalisation."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=400,
    n_features=15,
    n_informative=5,
    n_redundant=3,
    flip_y=0.12,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

depths = list(range(1, 16))
train_scores = []
test_scores = []

for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    train_scores.append(tree.score(X_train, y_train))
    test_scores.append(tree.score(X_test, y_test))
```

Then the figure and the printed table:

```python
plt.figure(figsize=(8, 4.5))
plt.plot(depths, train_scores, marker="o", label="Train accuracy")
plt.plot(depths, test_scores, marker="s", label="Test accuracy")
plt.xlabel("Tree max_depth")
plt.ylabel("Accuracy")
plt.title("Decision tree: depth versus overfitting")
plt.xticks(depths)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("overfitting_curve.png", dpi=150)
plt.close()

print("Saved overfitting_curve.png")
print()
print(f"{'depth':>5} | {'train':>7} | {'test':>7}")
print("-" * 25)
for depth, train_acc, test_acc in zip(depths, train_scores, test_scores):
    print(f"{depth:>5} | {train_acc:>7.3f} | {test_acc:>7.3f}")

best_depth = depths[test_scores.index(max(test_scores))]
print()
print(f"Best test accuracy at depth {best_depth}: {max(test_scores):.3f}")

forest = RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(X_train, y_train)
print(
    f"Random forest (no depth limit): "
    f"train {forest.score(X_train, y_train):.3f} | "
    f"test {forest.score(X_test, y_test):.3f}"
)
```

Run it:

```bash
python overfitting_curve.py
```

```text
Saved overfitting_curve.png

depth |   train |    test
-------------------------
    1 |   0.721 |   0.675
    2 |   0.796 |   0.733
    3 |   0.818 |   0.725
    4 |   0.839 |   0.733
    5 |   0.879 |   0.758
    6 |   0.900 |   0.792
    7 |   0.943 |   0.775
    8 |   0.957 |   0.742
    9 |   0.968 |   0.717
   10 |   0.971 |   0.750
   11 |   0.989 |   0.692
   12 |   1.000 |   0.742
   13 |   1.000 |   0.742
   14 |   1.000 |   0.742
   15 |   1.000 |   0.742

Best test accuracy at depth 6: 0.792
Random forest (no depth limit): train 1.000 | test 0.808
```

### Reading the table

The training column only goes up. From depth 1 to depth 12 it climbs from 0.721
to 1.000 and stays there, because the tree has run out of samples, not because it
found better rules.

The test column does not follow. It peaks at 0.792 at depth 6, wobbles between
0.692 and 0.775 after that, and ends no better than it started. Everything past
depth 6 is the tree fitting noise, in this case the 12 percent of labels that
`flip_y` deliberately inverted.

The forest reaches the same 1.000 training accuracy as the deepest tree and still
scores 0.808 on test, above the best single tree. That is the whole point of
averaging: it keeps the training fit and drops the variance.

Two lessons to carry forward:

1. A training score of 1.000 is a warning, not an achievement.
2. The best model is chosen on a set the model never trained on.

That second lesson is L2.5, and it is more subtle than it sounds, because the test
set must stay untouched while you tune.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Training accuracy 1.000, test 0.70 | Tree memorised the data | Set `max_depth` or `min_samples_leaf` |
| Forest improves forever with more trees | It does not, it plateaus | Watch the test curve, not the training one |
| Boosting test score falls as trees are added | Too many trees for noisy data | Lower `n_estimators`, lower `learning_rate` |
| SVM accuracy near chance | Forgot to scale | Fit `StandardScaler` on the training rows |
| SVM perfectly separates everything then fails | `gamma` too large | Lower `gamma`, lower `C` |
| `SVC` predict is very slow | Many support vectors, large dataset | Use `LinearSVC`, or reduce the data |
| Feature importances all near zero | Features are correlated and split the credit | Group correlated features first |

## Part 7: Checkpoint

```text
[ ] You can describe one split in a decision tree
[ ] You can explain why trees do not need scaling
[ ] You know that train 1.000 is not a good sign
[ ] You can say how bagging and boosting differ
[ ] You can explain the margin and the support vectors
[ ] You know that small C means strong regularisation
[ ] You can predict what a large gamma does to the boundary
[ ] overfitting_curve.py prints the table shown above
[ ] exercises.py prints 7/7 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and seven checks:

```bash
python exercises.py
```

1. **Depth sweep.** Write `depth_sweep(...)` that fits one tree per depth and
   returns the train and test scores. The depth 15 tree must reach 1.000 on
   training data.
2. **Tree versus forest.** Fit an unconstrained tree and a 100-tree forest on the
   same split. The forest must score higher on test.
3. **Gradient boosting.** Fit shallow boosted trees, `max_depth=3` and
   `learning_rate=0.1`, and confirm test accuracy above 0.75.
4. **Kernels on the moons data.** Scale the two interleaving moons with training
   statistics only, then compare `kernel="linear"` against `kernel="rbf"`. The RBF
   kernel must win by at least 0.05.

Two more with no automatic check:

- Add `min_samples_leaf=20` to the depth sweep and reprint the table. Which
  depths change, and does the best test score move?
- Print `rf.feature_importances_` next to the feature indices and find the five
  columns the forest relies on. Compare with `n_informative=5` in the generator.

## Part 9: What comes next

L2.5 replaces accuracy with metrics you can actually trust: balanced accuracy,
ROC-AUC, and Cohen's kappa, plus a cross-validation scheme that respects subjects.
Every model in this lecture will be re-scored there, and at least one of them will
look worse than it did here.
