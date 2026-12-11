# L2.7: Data Leakage

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.7` | ~2.5 hours (1 hour reading, 1.5 hours hands-on)

**Topics:** preprocessing leakage, feature selection leakage, group leakage across subjects, temporal leakage, a five point audit
**Expected output:** `leakage_demo.py` showing 0.88 accuracy on pure noise and 0.51 once fixed, and six solved checks in `exercises.py`
**Requires:** [L2.6 Pipelines and tuning](../lecture-06-pipelines-and-tuning/notes.md). You need pipelines and cross-validation, since every fix in this lecture is one of those two tools.
**Next:** [L2.8 Dimensionality reduction](../lecture-08-dimensionality-reduction/notes.md)

## What this lecture is

The failure mode that makes machine learning look better than it is. Leakage is
any path by which information from the rows you are testing reaches the model
while it trains. The code runs, the score is high, and the result does not survive
contact with new data. This lecture breaks the rules on purpose, four times, on
data with no signal at all, and measures how much fake accuracy each break buys.
The output starts at 0.88 on pure noise and ends at 0.51.

## Why we do it now

You have the tools from L2.5 and L2.6 that prevent leakage. Using them without
knowing what they prevent is memorising syntax. After this lecture, `make_pipeline`
stops being a convenience and becomes a guard you can name.

It is also the lecture that protects your future self. A leaked result takes weeks
of work to chase down, and it usually surfaces at the worst moment, when another
person tries to reproduce it. The audit at the end of Part 3 takes two minutes and
is worth every one of them.

## What you can do after this lecture

- Define leakage in one sentence and give four concrete examples.
- Explain why selecting features before splitting invents accuracy on pure noise.
- Explain why shuffled cross-validation inflates scores when several rows share a
  subject.
- Choose `GroupKFold` or `TimeSeriesSplit` and say why.
- Run the five point audit on any result you produce.
- Design a shuffle test that would catch leakage you did not anticipate.

## Where it leads

The Phase 2 project requires a working leakage demonstration, so this lecture is
part of the gate. Phase 3 returns to temporal leakage with filtering across a
recording. Phase 4 replaces the synthetic subject offsets here with real
covariance matrices, and the group structure becomes the whole point of the
experiment.

---

## Part 1: What leakage is

Leakage is information from the test rows arriving in training. That is the whole
definition. It has nothing to do with the model, the library, or how careful you
feel. It is a fact about data flow, and it can be checked.

Three properties make it dangerous:

1. It raises the score, so it never looks like an error.
2. It leaves no trace in the output, so nothing warns you.
3. It is invisible on the data you have and fatal on the data you do not.

Every example below is a way to move information the wrong way.

## Part 2: Four kinds of leakage

### 1. Preprocessing fitted on everything

```python
# WRONG: the scaler learns the mean of all rows, test rows included
X_scaled = StandardScaler().fit_transform(X)
scores = cross_val_score(LogisticRegression(), X_scaled, y, cv=5)

# RIGHT: the scaler is fitted inside each training fold
pipe = make_pipeline(StandardScaler(), LogisticRegression())
scores = cross_val_score(pipe, X, y, cv=5)
```

The leak is small when the preprocessing learns two numbers, the mean and the
standard deviation. It becomes large as soon as a preprocessing step uses the
labels: feature selection, supervised dimensionality reduction, target encoding.
Scaling leaks a little. Selection leaks a lot.

A second reason to keep preprocessing inside the pipeline: in production the
decoder receives one trial at a time. It cannot compute a mean from one trial, so
it must carry the training statistics. That is exactly what a fitted pipeline
does.

### 2. Feature selection before the split, the big one

This one is worth seeing at full size.

```python
rng = np.random.default_rng(42)
X_noise = rng.normal(size=(120, 2000))     # pure noise, no signal
y_noise = rng.integers(0, 2, size=120)     # random coin flips
```

There is nothing to learn. Any honest score is about 0.50.

Now select the 20 columns that correlate best with the labels across all 120 rows:

```python
X_leaky = SelectKBest(f_classif, k=20).fit_transform(X_noise, y_noise)
```

With 2000 candidate columns and 120 rows, some columns correlate with the random
labels by pure chance. The selection found them, using every row, including the
rows that cross-validation will later treat as unseen. Those 20 columns encode
label information that was computed on the test rows.

The same selection placed inside the pipeline is re-run inside each fold, on that
fold's training rows only. Chance correlations found there do not extend to the
held-out rows, so the score collapses back to chance.

Measured on this exact data:

```text
Leaky, SelectKBest before CV:   0.883
Clean, SelectKBest in pipeline: 0.508
Artificial inflation:           +37.5 percentage points
```

Thirty-seven points of accuracy from nothing. In published work the reported
figure is usually 15 to 27, depending on how many columns and how few rows. On a
small EEG dataset with a few hundred trials and thousands of band-power features,
the mechanism is identical.

### 3. Group leakage across subjects or sessions

Now the rows are not independent. Each subject contributes 30 trials, and each
subject's trials share a random offset in feature space, standing in for cap
placement, skull thickness, or electrode impedance.

The labels are random per subject. One subject's trials are all class 1, another's
all class 0, the rest mixed. Nothing about a trial predicts its label.

```python
X_subj = np.vstack([rng.normal(size=(30, 20)) + subject_offsets[s]
                    for s in range(8)])
y_subj = np.repeat(rng.integers(0, 2, size=8), 30)
groups = np.repeat(np.arange(8), 30)
```

With shuffled rows, the model sees each subject during training and during
testing. It learns the offset, which is a stable property of that subject, and
therefore predicts their labels almost perfectly. Accuracy reaches 1.000 on
random labels.

With `GroupKFold`, one entire subject is held out at a time. The offset is unseen,
and the score drops to 0.508.

```text
Shuffled rows across subjects: 1.000
GroupKFold by subject:         0.508
```

This is not a toy concern. It is the difference between "my decoder works" and "my
decoder works on the person it was trained on". L2.5 introduced `LeaveOneGroupOut`.
The numbers here are why it exists.

### 4. Temporal leakage

EEG is a time series, and neighbouring samples are nearly identical. Two failure
modes follow.

**Shuffled windows.** If you cut the recording into 1-second windows and shuffle
them into folds, adjacent windows land on opposite sides of the split. The model
sees a window at 10.0 s in training and its near-duplicate at 10.2 s in testing.
It recognises the neighbour rather than the task.

**Global filtering.** A zero-phase filter such as `scipy.signal.filtfilt` runs
forward and then backward over the whole recording. Sample 500 depends on sample
5000. Filter the data first and split later, and the test rows have influenced the
training rows before the model exists. Phase 3 proves this with a direct
measurement.

The fix is `TimeSeriesSplit`, which always trains on the past and tests on the
future:

```python
from sklearn.model_selection import TimeSeriesSplit

for train_idx, test_idx in TimeSeriesSplit(n_splits=4).split(X):
    assert train_idx.max() < test_idx.min()
```

When you have sessions, group by session and order the sessions by date. When the
data has both subjects and time, group by subject first and check the time order
second.

## Part 3: The five point audit

Run this before believing any number, including your own.

```text
[ ] 1. Did the split happen before scaling, imputing, PCA, or selection?
[ ] 2. Is every preprocessing step inside the pipeline that gets cross-validated?
[ ] 3. If rows share a subject or session, is the split grouped by it?
[ ] 4. If the data is ordered in time, is every test index later than every
       training index?
[ ] 5. If I shuffle the labels, does the score fall to chance?
```

Point 5 is the cheapest and the most revealing. Shuffle `y`, keep everything else
identical, and re-run the whole procedure:

```python
from sklearn.utils import shuffle

y_shuffled = shuffle(y, random_state=0)
score = cross_val_score(pipe, X, y_shuffled, cv=cv).mean()
```

A correct pipeline lands near chance, 0.50 for balanced two-class data. A pipeline
that scores well on shuffled labels is leaking, and the source is somewhere in the
steps that are not inside the pipeline.

## Part 4: Lecture output, the leakage demo

Create `leakage_demo.py`:

```python
"""What leakage is worth, measured on pure random noise."""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
X_noise = rng.normal(size=(120, 2000))
y_noise = rng.integers(0, 2, size=120)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

X_leaky = SelectKBest(f_classif, k=20).fit_transform(X_noise, y_noise)
leaky_scores = cross_val_score(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    X_leaky, y_noise, cv=cv,
)

clean_scores = cross_val_score(
    make_pipeline(
        SelectKBest(f_classif, k=20),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    ),
    X_noise, y_noise, cv=cv,
)
```

Then the group and time sections, and the printout:

```python
print(f"  Leaky, SelectKBest before CV:  {leaky_scores.mean():.3f}")
print(f"  Clean, SelectKBest in pipeline: {clean_scores.mean():.3f}")
print(f"  Artificial inflation:          +"
      f"{(leaky_scores.mean() - clean_scores.mean()) * 100:.1f} percentage points")
```

The full script in this folder also builds the subject-offset dataset and walks
`TimeSeriesSplit`, so you can see all four mechanisms in one run. Run it:

```bash
python leakage_demo.py
```

```text
Experiment 1: 2000 random columns, random labels
  True accuracy by construction: 0.500

  Leaky, SelectKBest before CV:  0.883
  Clean, SelectKBest in pipeline: 0.508
  Artificial inflation:          +37.5 percentage points

Experiment 2: the same noise, scaled outside the fold
  Scaling before the split:      0.600
  Scaling alone barely moves the score here, because the mean of pure
  noise carries no label information. The small excess is sampling noise
  on 24-row folds. Selection is what invents the signal.

Experiment 3: group leakage on noise with a subject offset
  Labels are random per subject, so truth is 0.50
  Shuffled rows across subjects:  1.000
  GroupKFold by subject:          0.508

Experiment 4: time order
  TimeSeriesSplit keeps every training index before every test index.
  fold 1: train 0-23, test 24-47, ordered: True
  fold 2: train 0-47, test 48-71, ordered: True
  fold 3: train 0-71, test 72-95, ordered: True
  fold 4: train 0-95, test 96-119, ordered: True
```

### Reading the output

Experiment 1 is the headline. 0.883 on data that cannot be predicted. The only
change in the clean version is where `SelectKBest` sits, and the score falls to
0.508, which is what randomness looks like.

Experiment 2 is a useful correction to the usual warning. Scaling outside the
split is wrong, and here it is worth almost nothing: 0.600 against 0.508, which is
one extra correct prediction per fold. The rule still stands, because the leak
grows with the number of learned parameters and because the labels can enter
through the scaler in less obvious ways. But the honest lesson is that not all
leaks are equal. Selection leaks, scaling barely does.

Experiment 3 shows why grouping matters more than any model choice. Same
pipeline, same data, same labels. Only the split changed, and the score moved from
1.000 to 0.508.

Experiment 4 shows the index bookkeeping that `TimeSeriesSplit` guarantees. Fold 1
trains on rows 0 to 23 and tests on 24 to 47. Never the other way round.

## Part 5: Catching leakage you did not plan for

The audit catches the four patterns in this lecture. Leakage has other forms, so
add two cheap checks to any result you plan to report.

**The shuffle test.** Shuffle the labels and re-run the full procedure. If the
score stays well above chance, something outside the pipeline is using the labels
or the test rows. This catches mistakes the audit does not name.

**The trivial baseline.** Score a `DummyClassifier` on the same split. If your
model barely beats it, the features carry little information and a high score
elsewhere deserves suspicion.

**The simpler model.** Compare against logistic regression on the same features.
A complex model that beats it by 20 points on 200 trials is usually reading
leakage, not signal.

Two more specific to BCI once you have real data in Phase 3:

- Score with a split by session, not by trial, and see how much the accuracy
  drops.
- Train on one subject, test on another, and compare with within-subject.

Both drops are real and both are worth reporting. A paper that reports only the
within-session number is telling you half the story.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Cross-validated 0.95, new data 0.55 | Selection or scaling outside the fold | Put every step in the pipeline |
| Score above 0.90 on random labels | Labels used before the split | Run the shuffle test to locate it |
| Cross-subject accuracy much lower than cross-session | Subject effects, normal | Report both, group by subject |
| Accuracy high on windows, useless on new recordings | Overlapping windows in both halves | Group windows by recording |
| Filtered data gives better results than raw | Global filter crossed the split | Filter inside the fold, or filter per epoch |
| Feature importances look perfect | Selection was fitted on all rows | Refit selection inside each fold |
| Nested CV score far below the search score | The search was overfitting the folds | Report the nested score |

## Part 7: Checkpoint

```text
[ ] You can define leakage in one sentence
[ ] You can explain the 2000-column noise experiment without notes
[ ] You can say why scaling leaks less than selection
[ ] You can explain why shuffled folds find a subject's offset
[ ] You can say which split to use for subjects and for time
[ ] You can run the five point audit from memory
[ ] You can design a shuffle test
[ ] leakage_demo.py prints the output shown above
[ ] exercises.py prints 6/6 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and six checks:

```bash
python exercises.py
```

1. **Prove selection leakage.** Score the leaky and the clean version on 2000
   random columns. The leaky score must exceed the clean one by more than 0.15,
   and the clean one must sit between 0.35 and 0.65.
2. **A leak-free helper.** Write `leak_free_cv_score(X, y)` that builds the
   pipeline, runs 5-fold stratified CV with balanced accuracy, and returns one
   number. On the breast cancer data it must exceed 0.94.
3. **Group folds.** Write `check_group_folds(...)` that returns `True` only if no
   group appears in both halves of any fold.
4. **Temporal folds.** Write `check_temporal_folds(...)` that returns `True` only
   if every training index is earlier than every test index.

Two more with no automatic check:

- Run the shuffle test on `leakage_demo.py`. Shuffle `y_noise`, rerun the leaky
  version, and confirm it still scores around 0.88. Explain why shuffling the
  labels does not fix selection leakage, and what does.
- Build a fifth experiment with 20 subjects and 200 trials each, where each
  subject has a small offset and the labels are real but weak. Compare shuffled
  CV against `LeaveOneGroupOut` and report both numbers as you would in a paper.

## Part 9: What comes next

L2.8 closes the phase with dimensionality reduction: PCA, and why it must also go
inside the pipeline. It is the last tool the Phase 2 project needs, and it comes
with the same leakage trap, because an unsupervised step fitted on all the data
still learns from the test rows.
