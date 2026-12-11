# L1.4: Axes, Reductions and Reshaping

**Phase 1: NumPy and Scientific Python** | Roadmap ID: `L1.4` | ~2.5 hours (1 hour reading, 1.5 hours hands-on)

**Topics:** `axis=0/1/2`, `keepdims=True`, the `(trials, channels, time)` layout, `reshape`, `transpose`, `np.newaxis`
**Expected output:** `eeg_shape_playground.py` printing every reduction and reshape on a `(288, 22, 985)` tensor, and eight solved checks in `exercises.py`
**Requires:** [L1.3 Broadcasting](../lecture-03-broadcasting/notes.md). The `keepdims` argument here replaces the `reshape(-1, 1)` you used there.
**Next:** [L1.5 Matplotlib and pandas](../lecture-05-matplotlib-and-pandas/notes.md)

## What this lecture is

The one idea that makes NumPy feel predictable: an axis number is the axis that
disappears. Say `axis=0` and the output loses axis 0. Everything else in this
lecture follows from that sentence. The output is a table of five reductions on a
real EEG shape, each answering a different scientific question, followed by the
four reshapes that downstream libraries ask for. When you finish, `(288, 22, 985)`
should read as naturally as `[1, 2, 3]`.

## Why we do it now

Phase 3 works entirely in three dimensions: trials, channels, time. Every
preprocessing step is a reduction or a reshape of that tensor. Referencing is
`mean(axis=1)`. Power is `var(axis=2)`. Normalisation is a reduction plus
broadcasting. Epoching is a reshape plus a slice.

It also goes wrong more often than anything else in this course. Choosing
`axis=0` when you meant `axis=1` produces a result with the right type and a
plausible shape, and only the science is wrong. Getting fluent here is cheaper
than debugging a decoder later.

The third reason is memory. Every reshape and transpose in this lecture is a view.
A `(288, 21670)` feature table costs nothing to build from a `(288, 22, 985)`
tensor, because no numbers move.

## What you can do after this lecture

- Predict the output shape of any reduction before running it.
- Explain what `axis=0`, `axis=1` and `axis=2` mean on a 3D EEG tensor.
- Use `keepdims=True` instead of `reshape(-1, 1)`.
- Compute an ERP, a power map, a channel mean, and a common average reference.
- Flatten a tensor for classical ML and expand it to 4D for a CNN.
- Explain why `transpose` swaps axes and `reshape` does not.
- Check whether a reshape gave you a view or a copy.

## Where it leads

L1.5 draws these arrays: an ERP plot, a power map, and a dataframe of features.
Phase 2 flattens `(n_trials, n_features)` for every classifier. Phase 3 builds
epochs, which is this lecture's reshape applied to continuous recordings. Phase 4
covariance matrices live on the channel axis, so `axis=1` becomes the important
one again.

---

## Part 1: The axis you name is the axis that vanishes

```python
import numpy as np

M = np.arange(12).reshape(4, 3)     # 4 rows, 3 columns

M.mean()          # a scalar, both axes collapsed
M.mean(axis=0)    # shape (3,), one mean per column
M.mean(axis=1)    # shape (4,), one mean per row
```

Read the third line carefully. `axis=1` means "collapse the columns", and what is
left is one number per row. The output has shape `(4,)`, and 4 is the length of
axis 0. The surviving axis is the one you did **not** name.

A useful check that costs nothing: `M.mean(axis=k).shape` should equal `M.shape`
with position `k` removed.

```python
shape = (4, 3)
axis = 1
expected = shape[:axis] + shape[axis + 1:]   # (4,)
```

Reductions that follow the same rule: `sum`, `mean`, `std`, `var`, `min`, `max`,
`argmin`, `argmax`, `prod`, `any`, `all`, `cumsum`. Two exceptions to remember:
`np.median` and `np.percentile` are functions, not methods, and they take `axis`
as a keyword too.

## Part 2: `keepdims=True`

In L1.3 the row mean had shape `(4,)` and subtracting it from a `(4, 3)` matrix
raised, so you wrote `.reshape(-1, 1)`. There is a cleaner way:

```python
X = np.arange(12).reshape(4, 3).astype(float)

X - X.mean(axis=1)                    # ValueError, (4, 3) against (4,)
X - X.mean(axis=1, keepdims=True)     # works, (4, 3) against (4, 1)
```

`keepdims=True` keeps the collapsed axis in the output, with length 1. The shape
becomes `(4, 1)` instead of `(4,)`, which broadcasts against `(4, 3)` along the
last axis, exactly what you wanted.

Use it whenever a reduction is the left side of a subtraction or a division:

```python
# Per-column standardisation, the classic form
X_scaled = (X - X.mean(axis=0, keepdims=True)) / X.std(axis=0, keepdims=True)
```

The rule of thumb: if the reduced array is about to be combined with the original,
reach for `keepdims=True`. `reshape(-1, 1)` still works, and you will see it in
older code, but `keepdims` states the intent rather than patching the shape.

## Part 3: The EEG tensor

From Phase 3 onwards, EEG data has this shape:

```text
axis 0: trials     288
axis 1: channels    22
axis 2: time       985 samples
```

Read `(288, 22, 985)` as "288 trials, each 22 channels of 985 samples". At 250 Hz
one trial is 3.94 seconds, which is a typical motor imagery trial.

Now the table that carries the whole lecture. Every row is a real operation on
that tensor, and every one answers a different question:

| Operation | Output shape | What it computes |
| :--- | :---: | :--- |
| `X.mean(axis=0)` | `(22, 985)` | grand average across trials, one ERP waveform per channel |
| `X.mean(axis=1)` | `(288, 985)` | channel average, one trace per trial |
| `X.var(axis=2)` | `(288, 22)` | variance over time, one power value per trial and channel |
| `X.mean(axis=(0, 2))` | `(22,)` | one overall voltage per electrode |
| `X.max(axis=(1, 2))` | `(288,)` | largest sample per trial |
| `X.mean(axis=1, keepdims=True)` | `(288, 1, 985)` | the channel average, ready to subtract |
| `X.std(axis=2, keepdims=True)` | `(288, 22, 1)` | the per-trace std, ready to divide by |

Three of these are worth naming properly, because Phase 3 uses them by name.

### The ERP

```python
erp = X.mean(axis=0)      # (22, 985)
```

The trial axis is gone, so what is left is one average waveform per channel. If
the trials are time-locked to a stimulus, that average is the event-related
potential, and the early peaks are the response you are trying to study. Averaging
288 trials also divides the noise by the square root of 288, about 17, which is
why an ERP is visible at all.

### Band power

```python
power = X.var(axis=2)     # (288, 22)
```

Variance over time of a band-passed signal is proportional to its power. One
number per trial and channel is a feature vector, which is exactly the shape a
classifier wants. A motor imagery decoder is often nothing more than this line
plus a logistic regression.

### The common average reference

```python
X_car = X - X.mean(axis=1, keepdims=True)
```

For every trial and every moment, subtract the average across all 22 electrodes.
The result has zero mean across channels at each sample, which removes noise that
every electrode picked up. This is a real preprocessing step in Phase 3, and it is
one line.

## Part 4: Reshapes and axis swaps

Different libraries want different layouts.

```python
X_flat = X.reshape(X.shape[0], -1)      # (288, 21670)
X_time_first = np.transpose(X, (0, 2, 1))  # (288, 985, 22)
X_4d = X[:, np.newaxis, :, :]           # (288, 1, 22, 985)
```

**Flattening for classical ML.** `(288, 22, 985)` becomes `(288, 21670)` because
`22 * 985 = 21670`. One row per trial. scikit-learn takes exactly this. The `-1`
means "work out this dimension", and here it resolves to 21670.

**Transposing.** `np.transpose(X, (0, 2, 1))` reads as "the new axis 0 is old axis
0, the new axis 1 is old axis 2, the new axis 2 is old axis 1". Channels and time
swap. Some plotting and deep learning code wants time before channels.

**Adding a singleton axis.** `np.newaxis` inserts a length-1 axis wherever you put
it. A 2D convolutional network often wants `(batch, channels, height, width)`, so
EEG becomes `(288, 1, 22, 985)`: one "image channel" holding the EEG. This is
Phase 5 material, and the operation is here because it is the same `indexing`
you met in L1.2.

### The mistake this lecture exists to prevent

```python
wrong = X.reshape(288, 985, 22)
```

That has the same shape as the transpose. It is not the same array.

```text
X[0, :4, 0]          -> [  4.571   9.48   -3.538 -15.272]
transpose[0, 0, :4]  -> [  4.571   9.48   -3.538 -15.272]
reshape[0, 0, :4]    -> [  4.571 -15.6    11.257  14.108]
```

The transpose row is four electrodes at one moment. The reshape row is four
consecutive time samples of one electrode. Reshape does not know what your axes
mean, so it cannot swap them; it only re-groups the flat buffer in reading order.

The habit: **use `transpose` to reorder axes, `reshape` to re-group data.** If you
find yourself reshaping to change the axis order, stop.

## Part 5: Lecture output, the shape playground

Create `eeg_shape_playground.py`:

```python
import numpy as np

TRIALS, CHANNELS, SAMPLES = 288, 22, 985
rng = np.random.default_rng(42)
X = rng.normal(loc=0.0, scale=15.0, size=(TRIALS, CHANNELS, SAMPLES))

rows = [
    ("X.mean(axis=0)", X.mean(axis=0), "grand average across trials"),
    ("X.mean(axis=1)", X.mean(axis=1), "channel average per trial"),
    ("X.var(axis=2)", X.var(axis=2), "variance over time"),
    ("X.mean(axis=(0, 2))", X.mean(axis=(0, 2)), "one value per electrode"),
]

for label, value, meaning in rows:
    print(f"{label:<34} | {str(value.shape):<16} | {meaning}")
```

The full script in this folder also applies the common average reference, a
per-trial z-score, the three reshapes, and the reshape mistake. Run it:

```bash
python eeg_shape_playground.py
```

```text
Synthetic EEG, shape (288, 22, 985) = 288 trials, 22 channels,
985 samples per trial at 250 Hz (3.940 s per trial).
Values drawn from a normal distribution with a standard deviation of 15.

The same data, five reductions, five different questions:

Operation                          | Shape            | Meaning
--------------------------------------------------------------------------------------------
X.mean(axis=0)                     | (22, 985)        | grand average across trials, one ERP per channel
X.mean(axis=1)                     | (288, 985)       | channel average, one trace per trial
X.var(axis=2)                      | (288, 22)        | variance over time, one power value per trial and channel
X.mean(axis=(0, 2))                | (22,)            | one overall voltage per electrode
X.max(axis=(1, 2))                 | (288,)           | largest sample per trial

Axis 0 is the one that disappeared in the first row. That is the rule:
the axis you name is the axis that the output no longer has.

keepdims=True keeps that axis as a length of 1, so the result still
broadcasts against the original:

  X.mean(axis=1, keepdims=True)  shape (288, 1, 985)
  X - car                         shape (288, 22, 985)
  largest remaining channel mean: 5.69e-15

Per-trial, per-channel z-score over time:
  mean over time, keepdims        shape (288, 22, 1)
  z-scored tensor                 shape (288, 22, 985)
  mean of the whole tensor:       5.75e-20
  std of the whole tensor:        1.000
  Per-trial stds are all 1.0, so the global std is 1.0 as well.

Reshapes and axis swaps, for the libraries downstream:

  X.reshape(X.shape[0], -1)       shape (288, 21670)
  np.transpose(X, (0, 2, 1))      shape (288, 985, 22)
  X[:, np.newaxis, :, :]          shape (288, 1, 22, 985)

Why reshape is wrong for swapping axes:
  X.reshape(288, 985, 22) has the same shape as the
  transpose, but the numbers sit in different places.
  X[0, :4, 0]        -> [  4.571   9.48   -3.538 -15.272]
  transpose[0, 0, :4] -> [  4.571   9.48   -3.538 -15.272]
  reshape[0, 0, :4]   -> [  4.571 -15.6    11.257  14.108]
  The transpose row is four channels at one moment. The reshape row is
  four consecutive samples of a single channel. They are different
  quantities, so reshape copies the layout but loses the meaning.

Memory: a reshape or transpose is a view, so it costs nothing.
  buffer of X: 49.93 MB
  flat shares memory with X:    True
  transpose shares memory with X: True

Flattening does not invent information. A (288, 21670) table is the
same 6.3 million numbers, laid out so that a model can treat each trial
as one row.
```

### Reading the output

The channel-mean residual is `5.69e-15`. That is floating point zero, spread over
6.3 million subtractions. When a number should be zero and prints as `1e-15`, the
arithmetic is correct.

The z-score section shows the other useful check. Each `(trial, channel)` trace was
scaled to mean 0 and std 1 over time, so the std of the whole tensor is exactly
1.000. If it were 0.98 or 1.02, one axis was handled twice or not at all.

The memory lines answer a question beginners ask a lot: "does flattening copy my
data?" No. `reshape` and `transpose` return views, so `np.shares_memory` is `True`
for both, and the 50 MB buffer is still one buffer.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Output has an unexpected extra dimension | Used `keepdims=True` and passed it on | Drop the axis with `squeeze` where you really want it gone |
| `IndexError: too many indices` | Array has fewer dimensions than you indexed | Print `shape` first |
| Power map has shape `(6,)` instead of `(20, 6)` | Reduced over the wrong axis | `X.var(axis=2)` for time, not `axis=0` |
| The ERP looks like noise | Averaged over the wrong axis, usually channels | `X.mean(axis=0)` collapses trials only |
| Values scrambled after reshape | Used reshape to swap axes | `np.transpose` or `np.swapaxes` |
| `cannot reshape array of size 6336 into shape (20, 1500)` | Wrong element count | Check `size` first; one `-1` only |
| `keepdims` result will not broadcast | Kept the wrong axis | The kept axis must be the reduced one |
| Write into a reshaped array changed the original | Reshape returned a view | `.copy()` before writing |

## Part 7: Checkpoint

```text
[ ] You can say which axis survives a reduction, without running it
[ ] You can predict the shape of all five rows in the table
[ ] You know why keepdims=True beats reshape(-1, 1)
[ ] You can write the ERP, the power map, and the CAR in one line each
[ ] You can flatten (288, 22, 985) to (288, 21670) and say why
[ ] You can add a singleton axis with np.newaxis
[ ] You know why transpose swaps axes and reshape does not
[ ] eeg_shape_playground.py prints the output shown above
[ ] exercises.py prints 8/8 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with five exercises and eight checks:

```bash
python exercises.py
```

1. **ERP.** Collapse the trial axis of a `(20, 6, 250)` tensor and confirm the
   result is `(6, 250)` and equals `X.mean(axis=0)`.
2. **Power map.** Collapse the time axis with `var` and confirm `(20, 6)`. The
   checker compares against `X.var(axis=2)`, so `std` fails on purpose.
3. **Time centring.** Write `center_over_time(eeg)` with `axis=2, keepdims=True`
   and confirm every trace has mean 0.
4. **Common average reference.** Write `apply_car_3d(eeg)` with
   `axis=1, keepdims=True` and confirm the channel mean is 0 at every moment.
5. **Reshape and expand.** Build `(20, 1500)` for classical ML and
   `(20, 1, 6, 250)` for a 2D CNN, and confirm the values survive both.

Two more with no automatic check:

- Take `(288, 22, 985)`, flatten it, and compute the position of the value
  `X[5, 3, 7]` in the flat row. Verify it with `X_flat[5, 3 * 985 + 7]`. Then do
  the same with the transpose and explain why the index arithmetic changes.
- Compute the ERP twice: once by averaging raw trials, once by averaging trials
  after a per-trial z-score. Plot both with the tools from L1.5 and explain which
  one shows the evoked response more clearly and why.

## Part 9: What comes next

L1.5 is plotting and tables: matplotlib for the ERP and the power map, pandas for
a feature table where each column has a name and each row is a trial. After that,
Phase 1 is done and Phase 2 starts with the same arrays fed into a classifier.
