# L1.5: Matplotlib and pandas

**Phase 1: NumPy and Scientific Python** | Roadmap ID: `L1.5` | ~3 hours (1 hour reading, 2 hours hands-on)

**Topics:** the object-oriented matplotlib API, stacked multi-channel traces, bar charts, topomaps with MNE, DataFrames, groupby, CSV export with `index=False`
**Expected output:** `plots_and_csv.py` writes three PNG figures and `trial_summary.csv`, and twelve solved checks in `exercises.py`
**Requires:** [L1.4 Axes, reductions and reshaping](../lecture-04-axes-reductions-and-reshaping/notes.md). You need `X.var(axis=2)` and `X.var(axis=(0, 2))` to make the numbers that get plotted.
**Next:** [Phase 2, machine learning foundations](../../phase-02-machine-learning-foundations/README.md)

## What this lecture is

How to look at the arrays you have been building. Two libraries, two jobs.
matplotlib turns an array into a figure, and the version worth learning is the
object-oriented one, where you hold the canvas and the axes in variables. pandas
turns an array into a labelled table, where columns have names and rows can be
filtered and grouped. The output is three figures and one CSV, all from the same
synthetic EEG dataset, and each one shows a different way of summarising a
`(trials, channels, time)` tensor.

## Why we do it now

Phase 1 has produced numbers. From here on, every claim you make about a dataset
needs a picture: a waveform to show the signal is clean, a bar chart to show a
channel is dead, a scalp map to show an effect is where the literature says it
should be. A pipeline you cannot look at is a pipeline you cannot debug.

pandas matters for a different reason. Phase 2 compares classifiers, and the
natural container for "eight models times five metrics" is a table. Phase 4
benchmarks Riemannian pipelines over subjects and sessions, and MOABB returns
dataframes. If you can only print arrays, you will spend those phases formatting
text by hand.

There is also a practical habit in this lecture: figures and CSVs are build
artifacts. The code is the source. They are regenerated on demand and kept out of
version control, which is why `.gitignore` lists the exact filenames.

## What you can do after this lecture

- Build a figure with `fig, ax = plt.subplots(...)` and save it with `savefig`.
- Plot several channels on one axis using vertical offsets and named ticks.
- Put two panels side by side and label both.
- Draw a scalp topomap from one number per electrode.
- Build a DataFrame from NumPy arrays, filter rows, and group by a label.
- Export a CSV without the index column and explain why that matters.
- Read a figure you wrote three months ago and know what it shows.

## Where it leads

Phase 2 plots decision boundaries and confusion matrices with the same
`fig, ax` pattern. Phase 3 plots raw recordings, filtered traces, and ERD maps.
Phase 4 plots covariance matrices and Riemannian distances. The DataFrame habit
starts in Phase 2 with a model comparison table and never leaves.

---

## Part 1: Stop using `plt.plot`

The short form works:

```python
import matplotlib.pyplot as plt

plt.plot([1, 2, 3], [4, 5, 6])
plt.show()
```

It also hides which figure you are drawing on. The moment you have two panels, or
two figures in one script, it becomes a source of bugs. Use the object-oriented
form instead:

```python
fig, ax = plt.subplots(figsize=(8, 4))

ax.plot(times, voltage, linewidth=1.5, label="C3")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (uV)")
ax.set_title("Single-channel EEG trace")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("trace.png", dpi=150)
plt.close(fig)
```

Two objects, two roles. `fig` is the canvas, the thing that gets saved. `ax` is
the plotting area, the thing that holds lines and labels. `tight_layout()` stops
labels from being clipped. `close(fig)` releases the memory, which matters in a
loop over 288 trials.

For several panels:

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(times, erp_c3)
axes[0].set_title("C3")
axes[1].plot(times, erp_c4)
axes[1].set_title("C4")
```

`axes` is a NumPy array of axes, so `axes[0]` and `axes[1]` work, and so does a
loop over `axes.flat`.

### Saving without a display

On a server, in a test, or in CI there is no window to show a figure in. Set the
backend before importing pyplot:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```

`Agg` draws into a buffer and never opens a window. `savefig` still works. This is
what `exercises.py` does, so the checker runs on a machine with no screen.

## Part 2: Stacked traces

All EEG channels oscillate around zero microvolts, so plotting nine of them on one
axis produces a knot. The standard trick is a vertical offset per channel:

```python
spacing = 55.0
for idx, name in enumerate(ch_names):
    offset = (len(ch_names) - 1 - idx) * spacing
    ax.plot(times, X[0, idx] + offset, linewidth=0.9)

ax.set_yticks([(len(ch_names) - 1 - idx) * spacing for idx in range(len(ch_names))])
ax.set_yticklabels(ch_names)
```

Two details make it readable. The offset is inverted, `(n - 1 - idx)`, so the
first channel in the list is drawn at the top, matching the order on a scalp map
from front to back. And the y ticks are moved to the offsets and relabelled with
channel names, so the axis reads `F3, Fz, F4, ...` instead of `0, 55, 110, ...`.

The traces still cross each other when the amplitude exceeds the spacing. That is
normal, and it is why the spacing is chosen to be a little larger than the
expected peak amplitude.

## Part 3: A topomap

A topomap takes one number per electrode and interpolates it across a head
outline. The number can be variance, band power, an ERD percentage, or a
classifier weight. MNE does the interpolation if you give it a montage:

```python
import mne

info = mne.create_info(ch_names=ch_names, sfreq=250.0, ch_types="eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))

fig, ax = plt.subplots(figsize=(4.5, 4))
im, _ = mne.viz.plot_topomap(ch_var, info, axes=ax, names=ch_names, show=False)
fig.colorbar(im, ax=ax, shrink=0.8, label="Variance (uV^2)")
```

`ch_var` is a 1D array with one value per channel, in the same order as
`ch_names`. `plot_topomap` returns the image and the contour set; you pass the
image to `colorbar` so the scale is visible. `show=False` and an explicit `axes=`
keep it inside your figure instead of opening its own.

The montage lookup is the part that fails first. Every name in `ch_names` must
exist in `standard_1020`, spelled exactly. A channel called `C3.` or `c3` will not
match, and MNE will warn and plot without it.

## Part 4: pandas

NumPy is for homogeneous numbers with a shape. pandas is for labelled tables,
where the columns are different quantities and the rows are records.

```python
import pandas as pd

df = pd.DataFrame({
    "trial_id": [0, 1, 2, 3],
    "label": ["left", "right", "left", "right"],
    "c3_var": [180.5, 95.2, 172.0, 88.4],
    "c4_var": [92.1, 185.0, 99.3, 179.6],
})
```

```text
   trial_id  label  c3_var  c4_var
0         0   left   180.5    92.1
1         1  right    95.2   185.0
2         2   left   172.0    99.3
3         3  right    88.4   179.6
```

The printed `0, 1, 2, 3` on the left is the index. It is not a column, it is
metadata, and it is the source of the `Unnamed: 0` problem in a moment.

### Filtering

```python
left_trials = df[df["label"] == "left"]      # rows where the mask is True
high_c3 = df[df["c3_var"] > 150.0]
```

The syntax looks odd the first time. `df["label"] == "left"` is a boolean Series,
and `df[...]` with a boolean Series keeps the matching rows. It is the same
boolean masking you learned in L1.2, with names attached.

### Grouping

```python
print(df.groupby("label")[["c3_var", "c4_var"]].mean())
```

```text
       c3_var  c4_var
label
left    176.25    95.7
right    91.80   182.3
```

`groupby` splits the rows by label, applies the reduction to the two named
columns, and puts the groups back together. This is the single most useful pandas
method for BCI work, because almost every result is "some metric per class" or
"some metric per subject".

### Exporting

```python
df.to_csv("trial_summary.csv", index=False)
```

`index=False` is not optional. Without it pandas writes the row numbers as the
first column with no name, and `pd.read_csv` reads that back as a column called
`Unnamed: 0`. It is the most common pandas mistake in student code, and it is
easy to spot: the column count grows by one on every round trip.

## Part 5: Lecture output, three plots and a table

Create `plots_and_csv.py`. It builds 40 trials of nine channels at 250 Hz, puts a
10 Hz rhythm on C3 for the left trials and on C4 for the right trials, then draws
the three figures and writes the CSV.

```python
CH_NAMES = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4"]
SFREQ = 250.0
N_TRIALS = 40
N_TIMES = int(2.0 * SFREQ)
TIMES = np.arange(N_TIMES) / SFREQ

rng = np.random.default_rng(42)
X = rng.normal(0.0, 6.0, size=(N_TRIALS, len(CH_NAMES), N_TIMES))
labels = np.array(["left"] * 20 + ["right"] * 20)
```

Run it:

```bash
python plots_and_csv.py
```

```text
Synthetic data: (40, 9, 500), 9 channels at 250 Hz

Wrote plot_1_stacked_eeg.png
  Nine traces would overlap without the offset, because every
  channel sits around 0 uV. The offset moves channel i up by
  55 uV per row and the y ticks carry the names instead of
  the numbers. Trial 0 is a left trial, so C3 shows the 10 Hz rhythm.

Wrote plot_2_channel_variance.png
  Variance over time, averaged over trials. C3 and C4 stand out
  because half the trials carry the 10 Hz rhythm on each of them.
  C3 92.8, C4 92.1, Cz 36.7 uV^2

Wrote plot_3_topomap.png
  The same nine numbers, placed at their 10-20 electrode positions
  and interpolated across the scalp. Two bright patches over the
  left and right sensorimotor areas, which is what the data encodes.

Wrote trial_summary.csv
  index=False matters. Without it pandas writes a leading unnamed
  column of row numbers, and the next read_csv turns it into a
  column called Unnamed: 0.

First five rows:
 trial_id label  c3_var  c4_var
        0  left  158.79   36.88
        1  left  145.43   33.01
        2  left  145.79   33.95
        3  left  149.30   34.93
        4  left  158.16   32.44

Mean variance per class:
       c3_var  c4_var
label
left   149.40   36.15
right   36.07  147.95

The left class has mean C3 variance well above C4, and the right
class is the mirror image. A single threshold on one of these two
columns is already a usable decoder.
```

### Reading the output

Figure 1 is the raw view, one trial, nine traces. The 10 Hz rhythm is visible on
C3 as a regular oscillation, and it is absent on the other channels. This is the
picture you check before trusting any later number.

Figure 2 trades detail for a summary. Variance over time is one number per
channel per trial, averaged over trials. C3 and C4 both sit near `92 uV^2` while
Cz sits at `36.7`. The two sensorimotor channels carry the task-relevant rhythm,
which is exactly what the physiology predicts.

Figure 3 places those same nine numbers on the scalp, and the two bright patches
land over the left and right motor areas. Nothing new was computed; the numbers
are the bars from figure 2, moved to their anatomical positions. That is what a
topomap is good for: showing that an effect has the spatial pattern you expected,
not just a large value.

The table is where the decoder lives. Splitting by label shows `149.40` against
`36.15` for C3 and `36.07` against `147.95` for C4. A rule as simple as "if C3
variance is larger than C4 variance, say left" would score close to 100 percent
on this synthetic data. Real data is much noisier, and Phase 2 is how you measure
it honestly.

The topomap and the montage call may print a `FutureWarning` about the montage
name on newer MNE versions, because the standard montages were renamed. The alias
still resolves, and the figure is correct. If you want the warning gone, use the
new name that the message suggests.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Figure is blank when saved | `show()` was called before `savefig`, or wrong figure | `savefig` before `show`, or use `Agg` and only `savefig` |
| Labels are cut off at the edge | No layout pass | `fig.tight_layout()` before saving |
| `Unnamed: 0` column appears after `read_csv` | Index was written to CSV | `to_csv(..., index=False)` |
| `KeyError: 'c3_var'` | Column name has a space or different case | Print `df.columns` and copy the exact name |
| Groupby result is missing a column | It was not in the list after `groupby` | `groupby("label")[["c3_var", "c4_var"]]` |
| Topomap has missing electrodes | Name not in the montage | Match spelling, or build a custom montage |
| All traces overlap into a blob | No vertical offset | Offset each channel, relabel the ticks |
| Plot takes minutes in a loop | Figures never closed | `plt.close(fig)` after saving |
| `UserWarning: Tight layout not applied` | More axes than the figure can hold | Larger `figsize`, or `constrained_layout=True` |

## Part 7: Checkpoint

```text
[ ] You can build a figure with fig and ax and save it with savefig
[ ] You can stack nine channels with offsets and named ticks
[ ] You can put two panels side by side
[ ] You can draw a topomap from one number per channel
[ ] You can build a DataFrame from arrays and filter rows by a condition
[ ] You can group by label and take a mean
[ ] You can export a CSV and say what index=False does
[ ] plots_and_csv.py writes three PNGs and trial_summary.csv
[ ] exercises.py prints 12/12 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and twelve checks:

```bash
python exercises.py
```

1. **Trial table.** Turn a `(20, 4, 250)` tensor into a DataFrame with
   `trial_id`, `label`, `c3_var`, `c4_var`. The checker verifies the column order,
   the row count, and that the variances come from channels 1 and 2.
2. **Groupby.** Return the mean of the two variance columns per label, and confirm
   that the left class beats the right on C3 by more than 50 microvolts squared.
3. **CSV round trip.** Save with `index=False`, read back with `pd.read_csv`, and
   confirm the columns are identical, the rows survive, and the numbers match.
4. **Stacked traces.** Write `plot_stacked_traces` returning `(fig, ax)` with one
   line per channel, offset ticks, channel labels, and a time axis. The checker
   inspects the axes, not the image.

Two more with no automatic check:

- Add a third panel to figure 1 that shows the average of all 40 trials for C3 and
  C4 on the same axes. You now have a raw trace, a summary bar chart, a scalp map,
  and an ERP in one figure.
- Take the `trial_summary.csv` you wrote, load it, and add a column `c3_minus_c4`
  that is `c3_var - c4_var`. Group by label and print the mean. Then write the
  same thing as a one-line NumPy expression on the raw array and compare. The
  point is to feel when a table is easier than an array.

## Part 9: What comes next

Phase 1 is finished. You can build arrays, slice them, broadcast them, reduce
them along any axis, reshape them, plot them, and turn them into tables. Phase 2
takes the flat `(n_trials, n_features)` matrix from L1.4 and asks the only
remaining question: given these features, how do you measure whether a model has
actually learned anything, rather than memorised the training set.
