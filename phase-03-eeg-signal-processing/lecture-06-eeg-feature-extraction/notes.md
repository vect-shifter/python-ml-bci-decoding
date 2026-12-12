# L3.6: EEG Feature Extraction

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.6` | ~3 hours (1 hour reading, 2 hours hands-on)

**Topics:** band power, Hjorth parameters, Morlet wavelets, trial covariance matrices, CSP intro

**Expected output:** `covariance_heatmaps.py` writing one three-panel figure of class-averaged covariance heatmaps, and eight solved checks in `exercises.py`

**Requires:** [L3.5 Epoching and the MNE workflow](../lecture-05-epoching-and-mne-workflow/notes.md). You need the `(n_trials, n_channels, n_times)` epochs that lecture builds.

**Next:** [L3.7 Covariance in depth](../lecture-07-covariance-in-depth/notes.md)

## What this lecture is

After L3.5 a motor imagery dataset is a three-dimensional array of shape
`(288, 22, 985)`: 288 trials, 22 channels, 985 samples per trial (about four
seconds at 250 Hz). The array is filtered, epoched, and aligned to the cue. It is
still not something a classifier can use.

This lecture is the step that turns that array into features. Four families, in
the order you should try them: band power, the Hjorth parameters, Morlet wavelet
time-frequency maps, and the per-trial spatial covariance matrix. The covariance
family is the one Phase 4 is built on, and this is where it first appears.

The output is `covariance_heatmaps.py`, a script that simulates two classes of
motor imagery trials, computes a covariance matrix per trial, and plots the class
averages. The exercises are four functions and eight checks.

## Why we do it now

L3.4 removed the artifacts that would have dominated the epochs, and L3.5 cut the
recording into trials. What is left is 21,670 numbers per trial, which is far too
many for 288 trials and most of those numbers are noise or phase.

Every decoder from here on consumes features, not voltages. L3.7 takes the
covariance matrix this lecture introduces and asks whether it can be inverted
safely, and Phase 4 turns it into the input of CSP and of the Riemannian
classifiers. Skipping the extraction step and flattening the epoch is the single
most common way a beginner's EEG classifier reaches 100 percent on training data
and chance on test data.

## What you can do after this lecture

- Say why `22 * 985` flattened voltages are not features, with two reasons.
- Compute log-band power for every channel and band, and explain why the log.
- Compute the three Hjorth parameters and read each one in a sentence.
- Say when a Welch PSD is not enough and a Morlet time-frequency map is needed.
- Compute a per-trial spatial covariance matrix and read its diagonal and its
  off-diagonal entries.
- Explain why a covariance matrix is phase-invariant while a voltage is not.
- Say in one paragraph why CSP needs class-averaged covariance matrices.

## Where it leads

L3.7 takes the `(C, C)` matrix from Part 5 and asks whether it is invertible:
symmetry, positive semi-definiteness, the singularity that average referencing
and ICA create, and Ledoit-Wolf shrinkage. Phase 4 then consumes it twice. CSP
(L4.2) solves a generalised eigenvalue problem between the two class averages and
keeps the spatial filters that maximise the variance ratio; Riemannian geometry
(L4.4) treats each covariance matrix as a point on the SPD manifold and skips CSP
entirely. Both start from the object this lecture builds, and the Phase 3 project
ends its pipeline with a shrinkage covariance estimate.

---

## Part 1: Why the raw epoch is not a feature

You have `X` of shape `(288, 22, 985)`. The naive move is to flatten each trial
into a row of raw voltages:

```python
n_trials, n_channels, n_times = X.shape
features = X.reshape(n_trials, n_channels * n_times)   # (288, 21670)
```

That is 21,670 features for 288 samples, and it fails for two independent reasons.

**It overfits instantly.** A linear classifier has more parameters than you have
examples by a factor of 75. It can separate any training set perfectly and it has
no reason to do anything sensible on a test trial. This is the Phase 2 lesson
about dimensionality repeated with EEG numbers.

**It is phase-sensitive.** A 10 Hz mu rhythm repeats every 100 ms. If the rhythm
in trial 2 starts 50 ms later than in trial 1, half a cycle, then every voltage in
trial 2 is the negative of trial 1. The brain state is identical, the feature
vectors are opposite, and the classifier learns from the timing of an oscillation
that is not time-locked to anything.

Feature extraction replaces `(n_trials, C, T)` with `(n_trials, n_features)` where
`n_features` is in the tens, not the tens of thousands, and where the value does
not move when the phase does. Band power, Hjorth parameters and covariance all
average away the phase by construction. That is the whole idea of the lecture.

## Part 2: Band power and log-band power

For every trial and every channel, compute a Welch periodogram and integrate the
power inside the bands you care about. For motor imagery the two useful bands are
mu, 8 to 12 Hz, and beta, 13 to 30 Hz.

```python
from scipy.signal import welch

# psd has shape (n_trials, n_channels, n_freqs) because axis=-1 is time
freqs, psd = welch(X, fs=sfreq, nperseg=int(sfreq * 2), axis=-1)

band_powers = []
for fmin, fmax in [(8.0, 12.0), (13.0, 30.0)]:
    mask = (freqs >= fmin) & (freqs <= fmax)
    power = np.trapezoid(psd[..., mask], freqs[mask], axis=-1)  # (trials, channels)
    band_powers.append(np.log(power + 1e-12))

features = np.concatenate(band_powers, axis=1)  # (trials, channels * 2)
```

With `C = 22` and 2 bands, each trial shrinks from 21,670 numbers to **44 clean
features**. That is a reduction of three orders of magnitude, and most of the
information a motor imagery decoder needs is still there.

Two details matter.

`nperseg=int(sfreq * 2)` gives two seconds per window, which is 0.5 Hz per bin at
250 Hz. The 8 to 12 Hz band therefore holds nine bins, from 8.0 to 12.0, and the
integration is a coarse but honest estimate of the power in the band. A shorter
window gives a coarser frequency grid, because the bin width is `sfreq / nperseg`,
and a noisier estimate per bin; a longer window resolves frequency better but
averages over more of the epoch, and on a three second trial there is not much
more to average.

`axis=-1` says that time is the last axis. Without it Welch reads the trials as
the signal and returns nonsense.

**Always take `np.log(power)`.** Raw power is strictly positive and heavily
right-skewed: most trials sit near zero and a few are enormous. Log-power is
roughly Gaussian, which is the assumption behind LDA and logistic regression, and
a difference in log-power is a ratio of powers, which is the quantity an ERD
percentage is built from. The `+ 1e-12` is there because a flat channel or an
empty band can give exactly zero, and `log(0)` is minus infinity. One `-inf` in a
feature matrix poisons every model downstream.

The log also turns the unit conversion into an additive constant: log of power in
microvolts squared differs from log of power in volts squared by the same constant
for every trial. As long as the constant is the same everywhere, a linear
classifier does not care. Mix units across subjects and it does.

## Part 3: Hjorth parameters

Three numbers, computed in the time domain with no FFT, for a single channel
signal `x`. Take the first difference `dx = np.diff(x)` and the second difference
`ddx = np.diff(dx)`:

```python
def hjorth_parameters(x):
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x = np.var(x)
    var_dx = np.var(dx)
    var_ddx = np.var(ddx)

    activity = var_x
    mobility = np.sqrt(var_dx / var_x)
    complexity = np.sqrt(var_ddx / var_dx) / mobility
    return float(activity), float(mobility), float(complexity)
```

**Activity** is `var(x)`, the total power in the channel. It is the same quantity
as the diagonal of the covariance matrix in Part 5, and for a band-passed trial it
is band power without the Welch step.

**Mobility** is `sqrt(var(dx) / var(x))`, an estimate of the mean frequency. For a
pure sine it is proportional to the frequency, so a 20 Hz tone has about twice the
mobility of a 10 Hz tone. The check in the exercises tests exactly that ratio, not
an absolute value: the constant of proportionality depends on the sampling
interval, because `np.diff` does not divide by `dt`.

**Complexity** is `mobility(dx) / mobility(x)`, how much the waveform deviates
from a pure sine. A sine has complexity about 1; a signal with two frequencies, or
one with noise on top, has a higher value.

The strengths are that they are cheap and that they do not need a window length or
a frequency grid. The weakness is that they are coarse: they describe spectrum and
bandwidth, not a specific band, so they cannot tell mu from beta when both are
present. Use them as a fast baseline, not as the final feature set.

One guard: a flat channel has `var(x) = 0` and the division gives `nan` or `inf`.
Reject or interpolate flat channels before computing Hjorth.

## Part 4: Morlet wavelets and time-frequency

A Welch PSD averages over the whole trial, so it tells you *which* frequencies
appeared but not *when*. For motor imagery, timing is often the interesting part:
the mu ERD starts a few hundred milliseconds after the cue, and the beta rebound
comes after the movement ends.

Morlet wavelets slide a localised oscillating kernel of each frequency along the
signal and produce a two-dimensional time-frequency representation, TFR:

```python
from mne.time_frequency import tfr_array_morlet

tfr = tfr_array_morlet(
    X, sfreq=250.0, freqs=np.arange(6, 32, 2), n_cycles=5, output="power"
)
```

`X` is `(n_trials, n_channels, n_times)`, the output is
`(n_trials, n_channels, n_freqs, n_times)`, and `np.arange(6, 32, 2)` gives 13
frequencies from 6 to 30 Hz.

`n_cycles` controls the trade-off. It is the number of cycles the wavelet spans,
so the window length is `n_cycles / frequency` seconds: 5 cycles is 0.625 s at
8 Hz and 0.167 s at 30 Hz. Longer wavelets resolve frequency better and time
worse, and at low frequencies a long wavelet can reach past the edge of a short
trial. That is the same edge problem as L3.4, in the time-frequency plane.

The TFR is a beautiful diagnostic plot and an awkward feature matrix: one trial
becomes `22 * 13 * 985` numbers before anything is reduced. In a pipeline you
average power over a window after the cue and over a few frequencies, and feed
those averages to the classifier. Use the full TFR to understand the data during
analysis, and hand the classifier the reduced version.

## Part 5: Spatial covariance matrices

Take one band-passed trial `X_i` of shape `(C, T)`, zero-mean per channel. Its
spatial covariance matrix is

```text
Cov_i = (X_i @ X_i.T) / (T - 1)
```

with shape `(C, C)`. `np.cov(trial)` computes the same thing: it subtracts the
channel means and divides by `T - 1`.

- **The diagonal `Cov_i[c, c]` is the variance of channel `c`.** For a band-passed
  trial, that is the band power of that channel, which is why Part 2 and this part
  are the same idea in two shapes.
- **The off-diagonal `Cov_i[c1, c2]` is how strongly the two channels move
  together.** Large positive entries mean the two oscillate in phase, which is
  what a single widespread rhythm produces.

For 22 channels the matrix has `22 * 22 = 484` entries, and because it is
symmetric only 253 of them are distinct. That is more than the 44 band-power
features and far fewer than 21,670, and it carries the spatial information that
band power per channel throws away.

The property that makes it a feature is **phase invariance**. Band power is
phase-invariant because it integrates over the whole trial. Covariance is
phase-invariant because a covariance does not depend on where in the cycle the
signal starts: shift every channel by the same time offset and the products and
the matrix are unchanged. That is exactly what the flattened voltages fail at.

Two practical notes. Compute the covariance on the band you will classify in,
which for Phase 4 is 8 to 30 Hz, not the 4 to 40 Hz used for epoching; a broad
band mixes rhythms with different spatial patterns. And because the diagonal holds
variances, every diagonal entry is non-negative and the matrix as a whole is
positive semi-definite by construction. That is the property L3.7 has to work
with, and on real data it is weaker than it sounds.

## Part 6: From covariance to CSP

The covariance matrix matters because the two classic Phase 4 methods consume it
directly.

**Common Spatial Patterns (CSP, L4.2)** takes the class-averaged covariance
matrices, `Cov_left` and `Cov_right`, and solves the generalised eigenvalue
problem

```text
Cov_left w = lambda * Cov_right w
```

The eigenvectors are spatial filters. The first ones maximise the variance ratio
between the two classes, so projecting a trial through them gives a signal that is
large in one class and small in the other. The features are the log-variance of
those projected signals. The exercise at the end of this lecture computes the raw
material for that step: the class means and their contrast.

**Riemannian geometry (L4.4)** does not solve for filters at all. It treats each
`(C, C)` covariance matrix as a point on the cone of symmetric positive definite
matrices, measures distances along that curved surface, and classifies by nearest
mean. The Phase 3 project ends with the shrinkage covariance estimate that makes
this safe.

Both methods need `Cov_right` to be invertible and both take a matrix logarithm,
and a real EEG covariance often is not invertible. That is L3.7.

## Part 7: Lecture output, covariance_heatmaps.py

Create `covariance_heatmaps.py` in this folder. It simulates the data so there is
nothing to download, and the simulation is seeded, so two runs print the same
numbers.

The simulation has 6 channels, `Fz, C3, Cz, C4, Pz, Oz`, 40 trials per class, and
3 seconds per trial at 250 Hz, which is 750 samples. Every trial is 4 uV of white
noise plus a shared 10 Hz rhythm of 6 uV on every channel. Then the class-specific
part: left-hand imagery puts 16 uV of 10 Hz on C3 and 5 uV on C4, and right-hand
imagery puts 5 uV on C3 and 16 uV on C4. That is the contralateral rule from L3.2
written as an amplitude, and it is the only thing that makes the two classes
different.

```python
def simulate_class(c3_amp, c4_amp):
    trials = np.zeros((N_TRIALS, len(CH_NAMES), N_TIMES))
    for i in range(N_TRIALS):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        trial = rng.normal(0.0, NOISE_UV, size=(len(CH_NAMES), N_TIMES))
        shared = SHARED_AMP_UV * np.sin(2.0 * np.pi * MU_HZ * TIMES + phase)
        trial += shared[None, :]
        trial[1] += c3_amp * np.sin(2.0 * np.pi * MU_HZ * TIMES + phase)  # C3
        trial[3] += c4_amp * np.sin(2.0 * np.pi * MU_HZ * TIMES + phase)  # C4
        trials[i] = trial
    return trials
```

Each trial gets its own random phase, which is the point: the two classes are
identical in mean voltage and differ only in the spatial distribution of variance.
No classifier can separate them from averaged waveforms, and covariance separates
them easily.

Run it:

```bash
python covariance_heatmaps.py
```

```text
Simulated 40 left-hand and 40 right-hand trials.
Channels: Fz, C3, Cz, C4, Pz, Oz  (6)
Samples per trial: 750  (3 s at 250 Hz)

Covariance shape per trial: (6, 6)
Left-hand mean covariance:   shape (6, 6), condition number 24.88
Right-hand mean covariance:  shape (6, 6), condition number 24.99

Variance contrast, left minus right:
  C3    +183.11
  C4    -180.77

Wrote covariance_heatmaps.png

The two class means differ most on the C3 and C4 diagonal entries.
That is the contralateral ERD: left-hand imagery desynchronises C4, so
the left-hand mean has more variance at C3 and less at C4, and the
contrast panel makes that sign pattern visible. CSP in L4.2 solves for
the spatial filters that maximise exactly this ratio.
```

### Reading the output

The shape is `(6, 6)` because there are six channels; the two class means have
the same shape as one trial's matrix.

The **condition number** is the ratio of the largest to the smallest eigenvalue.
Both classes give a value near 25, which says the variance is spread over a factor
of about 25 between the strongest and the weakest spatial direction. That is
healthy, not singular, and it is printed here because L3.7 is about what happens
when it is not: the same line on real data, after average referencing, can print a
number so large it is meaningless.

The **contrast** is the only panel with a sign. C3 is positive and C4 is negative:
left-hand trials have more variance at C3, right-hand trials have more at C4. The
two numbers are almost equal and opposite because the simulation is symmetric, and
that is the check that the script did what it claims.

Look at the mean heatmaps with the contrast panel closed. Each one is a mostly
uniform matrix with a bright diagonal at one electrode. The uniform part is the
shared 10 Hz rhythm, which makes every pair of channels co-vary; the bright
diagonal is the extra class-specific power at C3 or C4. A CSP filter has to find
the direction in which that bright diagonal is large in one class and small in the
other, which is why it needs both matrices at once.

## Part 8: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `features.shape` is `(20, 4, 2)`, not `(20, 8)` | Bands stacked with `axis=0` or left in a list | `np.concatenate(..., axis=1)` |
| `-inf` or `nan` in the feature matrix | `np.log(0)` on a flat channel or an empty band | `np.log(power + 1e-12)` |
| Covariance is `(750, 750)` | `np.cov` called on `trial.T` | `np.cov` on `(C, T)` gives `(C, C)` |
| Mobility is `nan` | `var(x) = 0` on a flat channel | reject or interpolate flat channels |
| `np.diff` on a 2D array gives the wrong axis | Hjorth written for one channel only | loop over channels, or pass one row |
| Band power identical in both bands | mask never intersects `freqs` | check `nperseg` and the mask bounds |
| TFR shape has time and frequency swapped | MNE returns `(trials, channels, freqs, times)` | read the shape, do not assume |
| 100 percent train accuracy, chance on test | flattened raw voltages | extract features, then classify |

The last row is the reason the lecture exists. If a motor imagery classifier looks
too good, check that the feature matrix is not just the epoch reshaped.

## Part 9: Checkpoint

```text
[ ] You can say why 21,670 flattened voltages are not features
[ ] You can compute mu and beta log-band power for a whole epoch
[ ] You can explain activity, mobility and complexity in one sentence each
[ ] You know the mobility ratio between a 10 and a 20 Hz tone
[ ] You can say what a Morlet TFR adds over a Welch PSD
[ ] You can compute a trial covariance and say what the diagonal means
[ ] You can say why covariance is phase-invariant
[ ] covariance_heatmaps.py prints the shapes and writes the figure
[ ] exercises.py prints 8/8 PASS
```

## Part 10: Exercises

The folder contains `exercises.py` with four exercises and eight checks:

```bash
python exercises.py
```

1. **Log-band power.** Write `extract_log_band_power(X, sfreq, bands)` returning
   `(n_trials, n_channels * n_bands)`. The checks verify the shape `(20, 8)` and
   that every value is finite.
2. **Hjorth parameters.** Write `hjorth_parameters(x)` returning the three floats.
   The checks verify it returns three numbers and that a 20 Hz tone has about
   twice the mobility of a 10 Hz tone.
3. **Trial covariances.** Write `compute_trial_covariances(X)` returning the
   `(n_trials, C, C)` tensor. The checks verify the shape and that the first
   matrix is symmetric.
4. **Class covariance contrast.** Write `class_covariance_contrast(covs, y)`:
   the mean covariance of each class and the difference. The checks verify that
   three `(C, C)` matrices come back and that the contrast is positive on the
   channel that carries the rhythm in class 0 and negative on the one that carries
   it in class 1.

Two more with no automatic check:

- Change the beta band from `13 to 30` to `13 to 40` Hz and compare the feature
  matrix. Explain which you would use for motor imagery and why the delta band is
  not in the list at all.
- Compute Hjorth complexity for a 10 Hz tone, for that tone plus white noise, and
  for white noise alone. Order the three and explain the ordering from the
  definition of complexity.

## Part 11: What comes next

L3.7 is about one matrix. The covariance you computed here is symmetric and should
be positive definite, and on real EEG it often is not: average referencing makes
one eigenvalue exactly zero, and removing ICA components makes several. L3.7
measures that, fixes it with Ledoit-Wolf shrinkage, and introduces the geometry
that Phase 4's Riemannian classifiers are built on. The Phase 3 project then
assembles the whole pipeline, ending with the covariance function this lecture
starts.
