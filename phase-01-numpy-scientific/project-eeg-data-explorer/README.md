# Phase 1 Project: EEG Data Explorer

**Phase 1: NumPy and Scientific Python** | NumPy, pandas, matplotlib, MNE | ~4 hours
**Requires:** L1.1 to L1.5, especially [L1.4 Axes and reshaping](../lecture-04-axes-reductions-and-reshaping/notes.md) and [L1.5 Matplotlib and pandas](../lecture-05-matplotlib-and-pandas/notes.md)

## What this project is

One script that builds a synthetic motor imagery dataset with the exact dimensions
of the BNCI2014_001 benchmark, then explores it the way you would explore a real
recording. 288 trials, 22 channels, 985 samples per trial, 3.94 seconds each. You
generate it, standardise it without touching the raw copy, average it by class,
compute per-channel variance, draw three figures, and export a summary table.

The dataset is synthetic, so nothing has to be downloaded and the numbers are
reproducible from a seed. Everything after that is the same work you will do on
real data in Phase 3.

## Why it exists

The shape `(288, 22, 985)` is not arbitrary. It is the shape of the most used
motor imagery dataset in the BCI literature, the one you will decode in Phase 4.
Building it yourself means that when you meet the real file, nothing about its
dimensions is new.

Four habits are graded here, and they are worth more than the code:

- **Reductions carry meaning.** `axis=0` is trials, `axis=1` is channels,
  `axis=2` is time. Choosing the wrong one gives a plausible number and a wrong
  conclusion.
- **A view is not a copy.** Standardising a slice of the raw array can rewrite the
  raw data. The checker compares the array before and after.
- **Figures are built, not sprinkled.** `fig, ax` pairs, labelled axes, saved to
  `figures/`, closed afterwards.
- **Tables need names.** A DataFrame with a `channel` column can be read by a
  human. A bare `(22,)` array cannot.

## What you get

A working `explorer.py` that prints the dataset summary, writes three PNG figures
and `channel_variance_summary.csv`, and a checker that grades eighteen criteria.

---

## The dataset

| Property | Value |
| :--- | :--- |
| Shape | `(288, 22, 985)` |
| dtype | `float64` |
| Sampling rate | 250 Hz |
| Trial length | 3.94 s |
| Labels | 144 left hand (`0`), 144 right hand (`1`) |
| Seed | `np.random.default_rng(42)` |
| Signal | background noise, standard deviation 6 uV, plus a 10 Hz rhythm |

The 22 channels, in order:

```text
Fz  FC3 FC1 FCz FC2 FC4
C5  C3  C1  Cz  C2  C4  C6
CP3 CP1 CPz CP2 CP4
P1  Pz  P2  POz
```

`C3` is index 7 and `C4` is index 11. Both are defined as module constants so the
checker and your code agree on them.

The 10 Hz rhythm is the point. In real motor imagery, imagining the left hand
desynchronises the mu rhythm over the right motor cortex, so C4 loses power while
C3 keeps it. This project encodes the mirror image of that:

- left hand trials: `+12` on C3, `-6` on C4
- right hand trials: `+12` on C4, `-6` on C3

The result is a dataset where a single variance comparison already separates the
two classes, which is what makes the figures readable and the table meaningful.

## Required functions

Open `explorer.py` and finish these seven functions. Keep the names and the
signatures exactly as written, because the checker imports the module and calls
them by name.

### `make_dataset()`

Return `(X, y)`. Follow the seven steps in the docstring: create the generator,
draw the noise, build the label array, build the 10 Hz rhythm, then add it to C3
and C4 with boolean indexing on `y`.

```python
X[left, C3, :] += 12.0 * rhythm
```

`left` is a boolean array of length 288. Combined with an integer channel index
and a full slice, that line adds the rhythm to one channel of every left trial at
once. No loop over trials, no loop over samples.

### `zscore_trials(X)`

Return a new array where every `(trial, channel)` trace has mean 0 and standard
deviation 1 over time. Use `axis=2` with `keepdims=True`, and do not modify `X`:

```python
mean = X.mean(axis=2, keepdims=True)
std = X.std(axis=2, keepdims=True)
return (X - mean) / std
```

The checker compares `X` against a copy taken before the call. `X_mean = X; X_mean
-= ...` fails, and so does writing into `X[:, :, :]`.

### `class_averages(X, y)`

Return a dictionary with two `(22, 985)` arrays:

```python
{"left_hand": ..., "right_hand": ...}
```

Average over trials only. The channel and time axes must survive, so the only
correct axis is 0.

### `channel_variance(X, y)`

Return a dictionary with three `(22,)` arrays:

```python
{"left_var": ..., "right_var": ..., "var_diff": ...}
```

Variance over trials and time is `axis=(0, 2)`. `var_diff` is `left_var -
right_var`, so it is positive where the left class has more power.

### `variance_table(X, y)`

Return a 22-row DataFrame with columns `channel`, `left_var`, `right_var`,
`var_diff`, in that order, with `channel` holding the 22 names in the order of
`CHANNELS`.

### `plot_class_averages(avgs)`

Two panels side by side, C3 and C4, each with one line per class against time in
seconds. Return `(fig, axes)`. Label both axes, title each panel with the channel
name, and add a legend.

### `plot_channel_variance(var)`

Grouped bar chart, 22 channel groups, two bars each. Return `(fig, ax)`. Rotate
the channel names so they do not overlap, and label both axes.

### `plot_topomap(var)`

Scalp map of `var_diff`. Return `(fig, ax)`. Use `mne.viz.plot_topomap` with the
`standard_1020` montage and `show=False`, and add a colour bar.

`main()` already calls all of these and writes the files. You do not need to
change it.

## Expected output

```bash
python explorer.py
```

```text
Dataset: shape (288, 22, 985), dtype float64
  float64 49.93 MB, float32 24.96 MB
  144 left-hand trials, 144 right-hand trials

Wrote figures/class_averaged_c3_c4.png
Wrote figures/channel_variance.png
Wrote figures/variance_topomap.png
Wrote channel_variance_summary.csv with 22 rows

channel   left_var  right_var  var_diff
     Fz  35.693317  35.884841 -0.191523
    FC3  36.038049  35.979464  0.058585
    FC1  35.857295  36.034232 -0.176937
    FCz  35.976346  35.836573  0.139773
    FC2  35.840217  36.183013 -0.342796
    FC4  35.857939  36.005905 -0.147966
     C5  35.973680  35.663528  0.310152
     C3 108.236273  53.754522 54.481751
     C1  36.007074  35.940096  0.066978
     Cz  35.890117  35.989931 -0.099814
```

Ten rows are printed, the CSV has all 22. The two numbers that matter are on the
`C3` row: `108.24` for the left class against `53.75` for the right, a difference
of `54.48`. That is the injected rhythm doing exactly what it should.

Before the functions are written, `explorer.py` prints one short line saying
`make_dataset()` is not finished and stops cleanly. It does not crash.

## How to run it

From this folder:

```bash
python explorer.py
python check_project.py
```

The checker imports your module, calls the seven functions, inspects the figures
without displaying them, then runs `main()` and checks the files on disk. It
continues after a failure, so one run shows the whole list.

`figures/` and `channel_variance_summary.csv` are generated files. They are listed
in `.gitignore` and are rebuilt by `python explorer.py`.

## Pass criteria

The project is complete when `check_project.py` prints `18/18 checks passed`.

```text
[ ]  dataset has shape (288, 22, 985) and dtype float64
[ ]  the 22 channel names match the README
[ ]  labels are 144 zeros and 144 ones
[ ]  the dataset is reproducible from the seed
[ ]  left trials carry more C3 power and right trials more C4 power
[ ]  zscore_trials standardises every trace over time
[ ]  zscore_trials leaves the raw dataset unchanged
[ ]  class_averages returns (22, 985) for both classes
[ ]  the averages are taken over trials only
[ ]  channel_variance returns three vectors of 22 values
[ ]  var_diff is left minus right
[ ]  the table has the four columns and 22 rows
[ ]  the table rows follow the channel order
[ ]  the class average figure has two panels with two lines each
[ ]  the variance figure has 22 grouped bars per class
[ ]  the topomap figure draws an image
[ ]  main() writes the three figures into figures/
[ ]  the CSV reloads cleanly with index=False
```

Each FAIL line names the check and prints what it actually received.

## If you get stuck

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Check 4 fails but the shapes are right | Used `np.random.normal` instead of a generator | `rng = np.random.default_rng(SEED)`, then `rng.normal(...)` |
| Check 5 fails | Rhythm added to every trial, or to the wrong electrodes | Index by `y == 0` and `y == 1`, and put the larger amplitude on the contralateral channel |
| Check 6 fails on the std | Divided by `X.std(axis=1)` or similar | Axis 2 is time |
| Check 7 fails | Arithmetic wrote into `X` | Build the mean and std first, then subtract into a new array |
| Check 10 fails | `axis=(0, 1)` | `axis=(0, 2)` keeps channels and collapses trials and time |
| Check 15 fails with 22 bars | Plotted one class | Two `bar` calls with an offset, `x - width/2` and `x + width/2` |
| Check 16 fails | Topomap opened its own figure | Pass `axes=ax` and `show=False` |
| Check 18 fails with `Unnamed: 0` | `to_csv` without `index=False` | `table.to_csv(CSV_PATH, index=False)` |

## Stretch goals

Optional, and not graded:

1. Add a signal-to-noise column to the table: the variance of the class average
   divided by the mean per-trial variance on the same channel. Channels where
   averaging helps most will stand out.
2. Repeat the exploration on a `float32` copy and report how much memory you saved
   and whether any of the printed variances changed.
3. Add a fourth figure: a `(22, 22)` correlation matrix between channels computed
   with `np.corrcoef`. Say which pairs are highly correlated and why neighbouring
   electrodes usually are.
4. Copy the finished functions into a Jupyter notebook with one cell per stage,
   and confirm the notebook runs top to bottom. The checker still grades
   `explorer.py`, so keep the functions there.

## What it prepares you for

Phase 2 takes the flat `(288, 21670)` version of this matrix and asks whether a
classifier can separate the two classes, and how to measure that honestly. Phase 3
replaces the synthetic signal with a real recording and keeps every operation you
wrote here. Phase 4 replaces the hand-made features with covariance matrices and
decodes the same 288 trials.

The phase summary and the full lecture list are in the
[Phase 1 README](../README.md).
