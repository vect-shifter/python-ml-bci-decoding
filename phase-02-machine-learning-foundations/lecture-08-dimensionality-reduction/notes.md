# L2.8: Dimensionality Reduction

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.8` | ~2.5 hours (1.5 hours reading, 1 hour hands-on)

**Topics:** why reduce dimensions, PCA, explained variance, supervised LDA, t-SNE and UMAP, where each one belongs
**Expected output:** `pca_and_lda.py` printing a variance curve, two balanced accuracies and a wine projection, and eight solved checks in `exercises.py`
**Requires:** [L2.7 Data leakage](../lecture-07-data-leakage/notes.md). PCA is another step that must live inside the pipeline.
**Next:** [The Phase 2 project](../project-classification-bake-off/README.md)

## What this lecture is

A way to turn many columns into a few, and a way to look at data you cannot draw.
PCA finds the directions with the most variance without using the labels. LDA
finds the directions that separate the classes best, and it does use the labels.
t-SNE squeezes the data into two dimensions for plotting and nothing else. The
lecture covers what each method optimises, where it belongs in the pipeline, and
the two mistakes that make PCA useless or dishonest. The output is a variance
curve plus a supervised projection that you can look at.

## Why we do it now

Phase 2 is nearly done, and this is the last tool the project needs. It is also the
last place leakage can hide, because an unsupervised step still learns from
whatever rows you show it.

The EEG motivation is concrete. Twenty-two channels with several frequency bands
give dozens to hundreds of features from a few hundred trials. Many of those
features are nearly duplicates, and a model that gets all of them can memorise.
Reducing to ten components usually keeps the accuracy and makes the model easier
to reason about. Phase 4 does the same thing with covariance matrices, where the
reduction is geometric rather than statistical.

## What you can do after this lecture

- Explain what a principal component is without using the word eigenvector first.
- Read a cumulative explained variance curve and choose a component count.
- Say why PCA needs standardised input, and what happens if you skip it.
- Explain the difference between PCA and LDA in one sentence each.
- Know that LDA is capped at `n_classes - 1` components.
- Use t-SNE for a picture, and explain why it must not go into a classifier.
- Keep every unsupervised step inside the cross-validated pipeline.

## Where it leads

The Phase 2 project asks for four models inside leak-free pipelines, and PCA is a
legal preprocessing step for any of them. Phase 4 replaces PCA with geometry-aware
methods on covariance matrices. Phase 5 uses learned representations instead of
fixed projections, which is the same idea with the projection trained end to end.

---

## Part 1: Why fewer columns

Three separate problems, three different reasons to care.

**Redundancy.** Adjacent EEG channels record overlapping sources. In the breast
cancer data, mean radius, mean perimeter, and mean area are almost the same
measurement in three units. A model given all three can put large positive and
negative weights on them that cancel out, which is a way to fit noise.

**Too many columns for too few rows.** With 100 features and 200 rows, a flexible
model can find a direction that separates any labelling you invent. Fewer, denser
features make that harder. This is not a guarantee, it is a bias toward simpler
solutions.

**Human limits.** Nobody can look at 30 dimensions. A two-dimensional projection
is often the fastest way to notice that your classes overlap, that one subject is
an outlier, or that the data has two clusters when you expected three.

Each method below solves one of these, and each has a cost.

## Part 2: PCA

### The idea

PCA asks: in which direction does the data spread out the most? It finds that
direction, calls it the first principal component, then finds the direction with
the next most spread that is perpendicular to the first, and so on.

```text
PC1: the line through the data with the largest variance
PC2: the largest variance direction perpendicular to PC1
PC3: perpendicular to both, and so on
```

Each component is a weighted sum of the original columns. The weights are the
eigenvectors of the covariance matrix, which is why the explanation always
mentions them, but you never compute them by hand: `sklearn.decomposition.PCA`
does it.

### Explained variance

Each component has a variance, and the total is the sum of all of them. The ratio
tells you how much of the data's spread one component accounts for:

```python
pca = PCA().fit(X_train_sc)
cumulative = np.cumsum(pca.explained_variance_ratio_)
```

On the breast cancer training rows, that curve looks like this:

```text
k=1    cumulative 0.439
k=2    cumulative 0.634
k=5    cumulative 0.852
k=10   cumulative 0.954
k=15   cumulative 0.987
k=20   cumulative 0.996
```

The first component alone carries 44 percent of the variance, and ten components
carry 95 percent of it, out of thirty original features. That is the compression
argument in one table.

Choosing `k` is a judgement:

- `n_components=0.95` lets the data decide and keeps as few as possible.
- A fixed `k` such as 10 keeps the pipeline simple and the runtime predictable.
- Too few components and you throw away signal, which shows up as underfitting.

### Two rules for PCA

**Rule 1: standardise first.** PCA maximises variance, and variance depends on
units. A column measured in the thousands has a huge variance before any signal
is considered, so PC1 becomes "that column" no matter what it means. Scaling each
column to mean 0 and standard deviation 1 puts them on equal footing.

```python
pipe = make_pipeline(StandardScaler(), PCA(n_components=10), LogisticRegression())
```

**Rule 2: fit PCA inside the pipeline.** PCA learns the covariance structure of
whatever rows you give it. Fit it on all rows and the test rows have shaped the
components, which is preprocessing leakage from L2.7. Inside a pipeline, the
components are learned on the training folds only.

### What PCA does not do

PCA never sees `y`. It keeps the directions with the most variance, and the
direction that separates your classes may have very little variance. An eye blink
is enormous in amplitude and carries no information about hand movement, so PCA
will happily give the blink the first component and the class signal the eighth.

That is the entire reason LDA exists.

## Part 3: LDA

Linear discriminant analysis uses the labels. It looks for directions that make
the class means far apart while keeping each class tight:

```text
maximise  (distance between class means) / (spread inside each class)
```

The result is a projection where the classes overlap as little as possible. It is
supervised dimensionality reduction, and it doubles as a classifier: fit it, then
predict.

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis(n_components=2)
X_wine_lda = lda.fit_transform(X_wine_scaled, y_wine)

print(X_wine_lda.shape)   # (178, 2)
```

### The component cap

LDA can produce at most `n_classes - 1` components. Two classes give one useful
direction, because after separating two means there is nothing left to separate.
Three classes give two, as in the wine data. The cap is a property of the maths,
not a setting: asking for more raises an error.

That cap is also what makes LDA a strong baseline for two-class BCI. It reduces
everything to one number per trial, and then a threshold decides the class. CSP
plus LDA in Phase 4 is exactly this shape, with CSP providing the spatial filter.

### PCA versus LDA

| | PCA | LDA |
| :--- | :--- | :--- |
| Uses labels | no | yes |
| Objective | maximum variance | maximum class separation |
| Maximum components | number of features | `n_classes - 1` |
| Common use | compression, denoising | supervised projection, classifier |
| Risk | keeps noise if the noise is loud | overfits with few samples per class |

Measured on the wine data, 178 rows, 13 features, 3 classes, 5-fold balanced
accuracy:

```text
LDA classifier:              0.9852
Logistic regression:         0.9838
```

Close, and LDA gets there using two dimensions instead of thirteen. On a dataset
this clean, both are near their ceiling. The interesting comparison is on EEG,
where LDA's low capacity is an advantage.

## Part 4: t-SNE, for pictures only

t-SNE takes high-dimensional points and places them in two dimensions so that
neighbours stay neighbours. It is excellent at revealing clusters and useless as a
classifier input.

```python
from sklearn.manifold import TSNE

X_2d = TSNE(n_components=2, perplexity=15, random_state=42).fit_transform(X_scaled)
```

Three rules:

1. **Visualisation only.** `TSNE` in scikit-learn has no `transform` method for
   new points. You cannot train on an embedding and predict on tomorrow's trial.
2. **Distances between clusters are not meaningful.** The algorithm preserves local
   neighbourhoods, not global geometry. Two clusters far apart in the picture may
   be close in reality.
3. **Cluster sizes are not meaningful either.** `perplexity` controls how many
   neighbours each point considers, and changing it changes the picture. Try 5,
   15, and 30 and see what survives.

UMAP is a faster alternative that does provide `transform` in a separate library.
The same advice applies: it is an exploratory tool, not a feature extractor you
should trust without evidence.

For BCI, t-SNE is useful once. Plot the trials from one subject coloured by class.
If the colours mix completely, no classifier will find a boundary, and you can stop
before tuning anything. That is a five-minute check worth doing.

## Part 5: Lecture output, variance and projections

Create `pca_and_lda.py`:

```python
"""PCA explained variance and a supervised LDA projection."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

X_bc, y_bc = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X_bc, y_bc, test_size=0.25, random_state=42, stratify=y_bc
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

pca = PCA().fit(X_train_sc)
cumulative = np.cumsum(pca.explained_variance_ratio_)
```

Then the prints, the two pipelines, the wine projection, and the two-panel figure:

```python
n_95 = int(np.searchsorted(cumulative, 0.95) + 1)

pca_10 = make_pipeline(
    StandardScaler(),
    PCA(n_components=10),
    LogisticRegression(max_iter=1000, random_state=42),
)
pca_10_scores = cross_val_score(pca_10, X_bc, y_bc, cv=cv, scoring="balanced_accuracy")

plain = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
)
plain_scores = cross_val_score(plain, X_bc, y_bc, cv=cv, scoring="balanced_accuracy")
```

The full script in this folder finishes with a cumulative variance panel and a
scatter of the wine data along the first two discriminant axes. Run it:

```bash
python pca_and_lda.py
```

```text
Breast cancer data: 569 rows, 30 features
Training rows: 426, test rows: 143

Variance explained by the first k components:
  k=1   cumulative 0.439
  k=2   cumulative 0.634
  k=5   cumulative 0.852
  k=10  cumulative 0.954
  k=15  cumulative 0.987
  k=20  cumulative 0.996

Components needed for 95 percent variance: 10 of 30

5-fold balanced accuracy on the full dataset:
  scaler + logistic regression, all 30 features: 0.9676
  scaler + PCA(10) + logistic regression:        0.9742

Wine data: 178 rows, 13 features, 3 classes
  LDA projection shape: (178, 2)
  LDA 5-fold balanced accuracy:              0.9852
  logistic regression 5-fold balanced accuracy: 0.9838

Saved pca_variance.png
```

### Reading the output

Ten components replace thirty features and the balanced accuracy goes from 0.9676
to 0.9742. The difference of 0.007 is inside the noise of 5-fold CV on 569 rows,
so the honest statement is that PCA did not hurt. The gain is in the model: 10
inputs instead of 30, less room to memorise, faster to fit.

Do not read this as "PCA improves accuracy". On a dataset where the informative
signal is spread thinly across many columns, PCA can drop accuracy by discarding
low-variance directions that mattered. The reason to use it is compression and
noise reduction, and the reason to measure it is that you cannot tell in advance
which effect you will get.

The figure on the left shows the elbow. The curve is steep until about five
components and flattens after ten. The right panel shows the wine data projected
by LDA: three clouds, one partially overlapping pair, which matches the 0.985
accuracy.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| PC1 equals one raw column | Forgot to scale | Put `StandardScaler` before `PCA` |
| PCA improves accuracy suspiciously | PCA fitted on all rows before the split | Put PCA inside the pipeline |
| `ValueError: n_components cannot be larger than min(n_features, n_samples)` | Asked for more components than the data has | Check `X.shape`, use `0.95` |
| LDA raises an error asking for too many components | `n_components` above `n_classes - 1` | Use at most `n_classes - 1` |
| `TSNE` has no `transform` | Used it as preprocessing | Use PCA or LDA for features, t-SNE for plots only |
| t-SNE picture changes completely every run | `random_state` not set, or perplexity is wrong | Fix the seed, try a few perplexities |
| Accuracy falls after PCA | Discarded low-variance signal | Take more components, or skip PCA for that data |

## Part 7: Checkpoint

```text
[ ] You can say what PC1 is in one sentence
[ ] You can read a cumulative variance curve and pick k
[ ] You know why scaling comes before PCA
[ ] You know why PCA belongs inside the pipeline
[ ] You can state the difference between PCA and LDA
[ ] You know the LDA component cap
[ ] You can explain why t-SNE does not belong in a classifier
[ ] pca_and_lda.py prints the output shown above
[ ] exercises.py prints 8/8 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and eight checks:

```bash
python exercises.py
```

1. **The 95 percent threshold.** Scale the training rows, fit `PCA(n_components=0.95)`
   on them, and read `n_components_` and the total explained variance. Expect
   about ten components and at least 0.95 of the variance.
2. **Leak-free PCA pipeline.** Build `make_pipeline(StandardScaler(),
   PCA(n_components=10), LogisticRegression(...))` and score it with 5-fold
   balanced accuracy above 0.94.
3. **LDA on three classes.** Project the wine data to two dimensions, shape
   `(178, 2)`, then use LDA as a classifier inside a pipeline and score above
   0.95.
4. **t-SNE embedding.** Project 60 standardised rows to two dimensions and check
   the shape. Notice that there is no `transform` to apply it to new rows.

Two more with no automatic check:

- Rerun the breast cancer comparison with `PCA(n_components=0.90)` and with
  `n_components=2`. Record the accuracy for each and describe where the drop
  starts. That is the practical cost of compression.
- Plot the first two principal components of the breast cancer data coloured by
  class, then the first two LDA directions. Which one separates the classes more
  cleanly, and by how much? The answer explains why supervised projections exist.

## Part 9: What comes next

The Phase 2 project is a bake-off. Four model families, each inside a leak-free
pipeline with its own tuning, scored with nested cross-validation, plus a leakage
demonstration and a two page report. Everything you need for it is in L2.1 to L2.8.
