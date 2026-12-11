# L2.1: What Machine Learning Actually Is

**Phase 2: Machine Learning Foundations** | Roadmap ID: `L2.1` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** supervised, unsupervised and self-supervised learning, data and labels, model, loss, optimisation, parameters versus hyperparameters, overfitting
**Expected output:** `ml_pipeline.py` printing the five-stage pipeline and a worked loss example, and nine solved checks in `exercises.py`
**Requires:** Phase 0 (functions, loops, dictionaries) and basic NumPy: arrays and `np.mean`. Phase 1 covers that in detail.
**Next:** [L2.2 The scikit-learn pattern](../lecture-02-scikit-learn-pattern/notes.md)

## What this lecture is

No code yet, just the map. Machine learning means writing a program that learns a
rule from examples instead of being told the rule. This lecture explains what
"learn" means here, the three ways a model can learn, the four parts every
training run has, and the one failure that ruins most beginner results:
overfitting. The output file prints the pipeline that every later lecture fills
in.

## Why we start the phase here

The rest of Phase 2 is scikit-learn: `fit`, `predict`, pipelines, cross-validation.
If you do not know what `fit` is trying to minimise, those calls are just
incantations. If you do know, every API in the phase becomes predictable.

The second reason is vocabulary. Papers and tutorials say "the model overfits",
"the loss did not converge", "the hyperparameters were tuned". Those three
sentences describe exactly the four parts below. Without them, you cannot read a
result or tell whether it is honest.

## What you can do after this lecture

- Explain the difference between a hand-written rule and a learned model.
- Sort a task into supervised, unsupervised, or self-supervised.
- Name the four parts of a training run and say what each one does.
- Compute mean squared error and accuracy by hand for small arrays.
- Look at a train score and a test score and say whether the model is
  underfitting, overfitting, or generalising.
- Tell a parameter from a hyperparameter.

## Where it leads

L2.2 shows the scikit-learn API that implements this loop. L2.3 to L2.4 cover
specific models. L2.5 and L2.7 cover honest evaluation, which is where overfitting
stops being a concept and becomes a number on your screen. Phase 5 returns to the
same four parts with neural networks.

---

## Part 1: Traditional programming versus learning

In traditional programming you write the rule:

```python
if signal_power > 5.0:
    prediction = "left hand"
else:
    prediction = "right hand"
```

The threshold `5.0` came from a human. It is a guess, and it does not adapt when
the next subject has a different signal scale.

Machine learning flips the direction:

```text
Traditional:   data + hand-written rules  ->  answers
Machine learning:  data + known answers   ->  learned rule (model)
```

You give the computer many examples with the correct answer attached. The
algorithm searches for a rule that reproduces those answers and, hopefully, also
works on new examples it has never seen.

That last part is the whole difficulty. Fitting the examples you already have is
easy; predicting a new one is the skill.

### What a "model" is, concretely

A model is a formula with adjustable numbers. For a straight line:

```text
prediction = w * x + b
```

`x` is the input, `w` and `b` are the adjustable numbers, and the training
algorithm chooses them. A neural network in Phase 5 is the same idea with
millions of numbers and a much more complicated formula.

For EEG, `x` might be the power in a frequency band for one trial, and the
prediction might be "left hand" or "right hand". The model does not know what a
hand is. It only sees numbers and labels.

## Part 2: The three learning paradigms

| Paradigm | What you give it | What it learns | EEG example |
| :--- | :--- | :--- | :--- |
| Supervised | inputs `X` and labels `y` | a mapping from `X` to `y` | classify a trial as left versus right hand imagery |
| Unsupervised | inputs `X`, no labels | structure: clusters, directions, a smaller representation | group trials by brain state, or compress channels with PCA |
| Self-supervised | unlabeled `X` only, plus an automatic task | a general representation of the signal | hide part of a recording and train the model to reconstruct it |

**Supervised** is what most of this course uses, because the public datasets come
with labels: this trial was left hand, that one was right hand.

**Unsupervised** methods do not need labels. PCA, which you meet in L2.8, finds
directions with the most variance. Clustering finds groups. You still have to
interpret the groups yourself.

**Self-supervised** learning creates labels from the data itself. A common
pretext task is to mask 20 percent of the signal and ask the model to predict the
missing part. No human labels are needed, so the model can train on thousands of
hours of raw EEG. Phase 6 covers the models built this way.

Why the distinction matters here: EEG labels are expensive. A subject has to sit
through a calibration session, and one bad session wastes hours. Unlabeled
recordings are cheap. That imbalance is why self-supervised and transfer learning
are active research areas.

## Part 3: The four parts of every training run

Every supervised setup, from a straight line to EEGNet, has these four parts.

1. **Data.** `X` is a table of shape `(n_samples, n_features)`. Each row is one
   example, each column is one measurement. `y` holds one label per row.
2. **Model.** The formula with adjustable numbers, called **parameters** or
   **weights**.
3. **Loss.** One number that says how wrong the current predictions are. Lower is
   better.
4. **Optimisation.** The procedure that changes the parameters to make the loss
   smaller.

### Two common losses

For regression, where the prediction is a number, mean squared error:

```text
MSE = mean((y_true - y_pred) ** 2)
```

Squaring does two things: it makes every error positive, and it punishes large
errors much more than small ones. Being off by 2 costs 4; being off by 10 costs
100.

For classification, where the prediction is a class, cross-entropy (log loss):

```text
loss = -mean(log(probability assigned to the correct class))
```

If the model says the correct class has probability 0.99, the loss is small. If it
says 0.01, the loss is large, and it grows without limit as the probability
approaches zero. A confident wrong answer is punished hardest, which is exactly
what you want.

### The training loop

```text
1. Start with random parameters.
2. Predict on the training data.
3. Compute the loss.
4. Nudge every parameter a little in the direction that lowers the loss.
5. Repeat 2 to 4 until the loss stops improving.
```

Step 4 is gradient descent. The gradient is the slope of the loss with respect to
each parameter. Move downhill, repeat. The size of the nudge is the **learning
rate**: too small and training crawls, too large and the loss jumps around or
explodes.

In scikit-learn, `model.fit(X, y)` runs this loop for you. In PyTorch, Phase 5,
you write steps 2 to 4 explicitly, about five lines per batch.

### Parameters versus hyperparameters

- **Parameters** are learned during `fit`: regression weights, network weights,
  the split points inside a decision tree.
- **Hyperparameters** are chosen by you before `fit`: `C` in a support vector
  machine, `max_depth` in a tree, the learning rate, the number of trees.

The difference matters because hyperparameters are not learned from the training
data by the model. You have to search for them with cross-validation (L2.6), and
that search is a place where data leakage creeps in (L2.7).

## Part 4: Overfitting, underfitting, generalisation

A high score on the data you trained on proves almost nothing. A model with enough
capacity can memorise the training set and score 100 percent while being useless
on anything new.

```text
Underfitting:      train 55%   test 52%   -> too simple, or not trained enough
Good fit:          train 91%   test 89%   -> learned the pattern, small gap
Overfitting:       train 98%   test 62%   -> memorised the training set
```

The gap between train and test is the warning sign. A small gap with high scores
is what you want. A large gap means the model learned details of the training
samples that do not repeat.

### Why this is the central problem in BCI

A typical motor imagery dataset has 144 trials per class per subject. That is tiny.
With 22 channels and 1,000 time points, one trial has 22,000 numbers, and the
model has 288 labelled examples. There is far more room to memorise than to
generalise.

Three consequences run through the rest of the course:

1. Simple models are competitive. CSP plus LDA, from Phase 4, often matches a deep
   network on this data size.
2. Evaluation has to be honest. A random split of trials from the same session can
   share noise between train and test, so the score is too high. L2.5 and L2.7
   show this with measured numbers.
3. Any preprocessing that sees the test data must be inside the cross-validation
   loop. Scaling on the full dataset is the classic mistake, and it is worth 15 to
   27 percentage points of fake accuracy.

## Part 5: Lecture output, the pipeline

Create `ml_pipeline.py`:

```python
"""The five stages of a supervised machine learning pipeline."""

import numpy as np

print("Supervised ML pipeline")
print()
print("  1. DATA          X (samples, features) and y (labels)")
print("  2. SPLIT         train and test, before any preprocessing")
print("  3. FIT           scaler, feature selection, model: train only")
print("  4. TRANSFORM     apply the frozen train objects to test")
print("  5. EVALUATE      compare train and test, check for overfitting")
print()

y_true = np.array([1.0, 2.0, 3.0, 4.0])
y_pred = np.array([1.0, 2.0, 3.0, 5.0])
mse = np.mean((y_true - y_pred) ** 2)
print(f"Regression example: MSE = {mse:.3f}")

y_true_cls = np.array([0, 1, 1, 0, 1, 0])
y_pred_cls = np.array([0, 1, 0, 0, 1, 1])
accuracy = np.mean(y_true_cls == y_pred_cls)
print(f"Classification example: accuracy = {accuracy:.0%}")

print()
print("Train and test scores:")
for train, test in [(0.55, 0.52), (0.91, 0.89), (0.98, 0.62)]:
    if train < 0.70 and test < 0.70:
        label = "underfitting"
    elif train - test > 0.15:
        label = "overfitting"
    else:
        label = "good fit"
    print(f"  train {train:.2f}  test {test:.2f}  ->  {label}")
```

Run it:

```bash
python ml_pipeline.py
```

```text
Supervised ML pipeline

  1. DATA          X (samples, features) and y (labels)
  2. SPLIT         train and test, before any preprocessing
  3. FIT           scaler, feature selection, model: train only
  4. TRANSFORM     apply the frozen train objects to test
  5. EVALUATE      compare train and test, check for overfitting

Regression example: MSE = 0.250
Classification example: accuracy = 67%
Train and test scores:
  train 0.55  test 0.52  ->  underfitting
  train 0.91  test 0.89  ->  good fit
  train 0.98  test 0.62  ->  overfitting
```

### Why the split comes second, not third

The order in the diagram is deliberate. You split before you scale, before you
select features, and before you touch the test set. If you compute the mean of the
whole dataset first, the test set has already influenced training. The model is
then evaluated on data it indirectly saw, and the score is optimistic.

This is called leakage. L2.7 is a full lecture on it, with a demo that inflates
accuracy on pure noise. For now, remember the order: split first.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Train 100%, test 55% | Memorised the training set | Simpler model, more data, regularisation |
| Train 52%, test 50% | Model too simple or not trained | More capacity, better features |
| Test score changes every run | No fixed `random_state` | Set a seed and record it |
| Test score suspiciously high | Leakage, or test set used for tuning | Split first, tune inside CV |
| Loss becomes `nan` | Learning rate too large, or bad labels | Lower the rate, check the data |
| Accuracy high but one class never predicted | Imbalanced classes | Report balanced accuracy and per-class scores |

## Part 7: Checkpoint

```text
[ ] You can explain the difference between a rule and a learned model
[ ] You can sort three tasks into supervised, unsupervised and self-supervised
[ ] You can name the four parts of a training run
[ ] You can compute MSE and accuracy for small arrays by hand
[ ] You can tell a parameter from a hyperparameter
[ ] You can look at train 0.98 and test 0.62 and name the problem
[ ] ml_pipeline.py prints the output shown above
[ ] exercises.py prints 9/9 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with five exercises and nine checks:

```bash
python exercises.py
```

Replace every `None` with your answer. The checker prints PASS or FAIL for each
check and continues after a failure.

1. **Paradigm.** Label three tasks as `"supervised"`, `"unsupervised"`, or
   `"ssl"`.
2. **MSE.** Compute `mean((y_true - y_pred) ** 2)` with NumPy.
3. **Accuracy.** Compute the fraction of exact matches between two label arrays.
4. **Diagnosis.** Write `diagnose_fit(train_acc, test_acc)` with the rules from
   the lecture: both below 0.70 is underfitting, a gap above 0.15 is overfitting,
   everything else is a good fit.
5. **Vocabulary.** Label four quantities as `"parameter"` or `"hyperparameter"`.

Two more with no automatic check:

- Write down one EEG task for each paradigm. For self-supervised, describe the
  pretext task in one sentence.
- Change the last pair in `ml_pipeline.py` to train 0.75, test 0.72 and explain
  why the label changes.

## Part 9: What comes next

L2.2 turns the four parts into three method calls. You will load a real dataset,
split it, fit a scaler on the training half only, and compare three models in a
table. After that, each lecture adds one model family or one evaluation tool, and
by L2.8 you have everything the Phase 2 project needs.
