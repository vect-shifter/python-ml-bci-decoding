# L3.4: Artifacts, ICA and Temporal Leakage

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.4` | ~3 hours (1 hour reading, 2 hours hands-on)

**Topics:** eye, muscle and heart artifacts, ICA as source separation, fitting ICA on the training split only, the boundary leak of a zero-phase filter
**Expected output:** `ica_and_edge_demo.py` printing two tables, one figure, and ten solved checks in `exercises.py`
**Requires:** [L3.3 Digital filtering](../lecture-03-digital-filtering/notes.md). You need `sosfiltfilt`, the band-pass, and the edge effect that filtering both ways creates.
**Next:** [L3.5 Epoching and the MNE workflow](../lecture-05-epoching-and-mne-workflow/notes.md)

## What this lecture is

A filtered recording still contains things that are not brain activity. A blink is
100 to 300 microvolts and sits at 1 to 5 Hz, inside the passband, so no filter can
remove it without removing the rhythms beside it. ICA is the tool for this: it
takes the channels as a mixture and separates them into components, one of which
is usually the blink.

The lecture also finishes the leakage story that L3.3 began. ICA is fitted to data,
so fitting it on the training and test halves together moves test information into
the model. The zero-phase filter does the same through its backward pass. Both are
measured here, on synthetic data where the true blink is known.

## Why we do it now

L3.3 produced a signal with no drift and no mains hum. That is enough to see a mu
rhythm on a plot, but not enough to epoch it. A single blink is larger than the
rhythm and lands in every trial of a frontal channel, and one bad trial can shift a
class mean. The next lecture cuts trials and averages them, and averaging only
works when the trials are free of blinks and movement spikes.

There is a second reason. Everything from here on is a fitted object: an ICA, a
classifier, a covariance estimate. Phase 2 taught that a fitted object may only see
the training split. ICA is the first place in the EEG pipeline where that rule has
teeth, because the fit is spatial and a leak is hard to see afterwards.

## What you can do after this lecture

- Tell an EOG, an EMG and an ECG artifact apart by shape, frequency and channel.
- Explain what ICA separates and why the blink often lands in one component.
- Fit ICA on a training split, choose a component by correlation, and apply the
  frozen object to a held-out split.
- State in one sentence why fitting ICA on train plus test is leakage.
- Measure how much energy a spike in the test split puts into the train split when
  the recording is filtered before the split.
- Read a correlation-before and correlation-after pair and say whether a component
  removal worked.

## Where it leads

L3.5 uses the cleaned recording to build `mne.Epochs`, rejects the trials that are
still too large, and averages them. Every project in the rest of the course keeps
the same split discipline: fit on train, apply to test. Phase 4 goes one step
further and fits the classifier itself on covariance matrices, where a leak is
harder to spot than a blink correlation.

---

## Part 1: Three artifacts that are not brain activity

Scalp EEG is 10 to 100 microvolts. Sources outside the brain are often larger.

| Artifact | Source | Shape and frequency | Strongest channels |
| :--- | :--- | :--- | :--- |
| EOG | blinks and eye movements | 1 to 5 Hz, 100 to 300 uV, smooth and slow | Fp1, Fp2, Fz |
| EMG | jaw clench, brow, neck | broadband above 20 Hz, spiky bursts | T7, T8, F7, F8 |
| ECG | heartbeat, the QRS complex | regular sharp pulse near 1 Hz | widespread, often every channel |

A 4 to 40 Hz band-pass helps with the slow drift around the blinks and with the
part of the muscle noise above 40 Hz. It does not help with the blink itself,
because the blink has most of its energy between 1 and 5 Hz and the filter passes
4 to 5 Hz of it, nor with the muscle noise between 20 and 40 Hz, which is inside
the band. Filtering works on frequency. These artifacts need a method that works
on space.

The three artifacts also differ in how they spread. A blink is strongest at the
front and falls off quickly towards the back, so its pattern across channels is
fixed. Muscle noise is local to the electrodes near the jaw. The heartbeat is
nearly common to all channels. That difference in spatial pattern is what ICA
uses.

## Part 2: ICA as unmixing

Picture four microphones in a room with four people talking. Each microphone
records all four voices at different volumes. ICA takes the four recordings and
returns four signals, each dominated by one voice, without being told which is
which. The scalp is the same setup: each electrode records every source, weighted
by distance and by the tissue in between.

ICA assumes the sources are statistically independent and at most one of them is
Gaussian. Under that assumption it finds an unmixing matrix `W` such that

```text
sources = W @ channels
```

and the rows of `sources` are as independent as it can make them. For EEG this
works well for blinks, because a blink is a large, sparse, non-Gaussian event that
appears on many channels with one spatial pattern. It works less well for two
brain rhythms that are correlated with each other, and it cannot separate two
sources that have the same spatial pattern.

The practical sequence in MNE:

1. High-pass at 1 Hz or so. ICA cannot fit slow drift, and the drift makes the
   iteration converge badly or not at all.
2. Fit `mne.preprocessing.ICA` on the recording and fix `random_state`.
3. Find the artifact component. Two common ways: correlate each component with an
   EOG channel (`ica.find_bads_eog`) or, as here, correlate with a known blink
   template.
4. Set `ica.exclude` to the component index.
5. Call `ica.apply(raw.copy())` to reconstruct the channels with that component
   left out.

ICA is a rotation, not a deletion. Excluding a component subtracts its contribution
from every channel and leaves the rest of the signal in place. That is why it can
remove a blink without smoothing the data.

## Part 3: Train-only ICA, and why it matters

ICA learns `W` from the data. The entries of `W` depend on the covariance of the
recording, so they carry information about every sample that went into the fit. If
the fit sees the test half, the unmixing matrix already knows something about the
trials it will later be scored on. That is spatial leakage, the same failure as
scaling a feature with the mean of the full dataset.

The correct order:

```text
split into raw_train and raw_test first
fit ICA on raw_train only
choose ica.exclude from raw_train only
apply the frozen ica to raw_train.copy() and raw_test.copy()
```

Applying is a matrix multiply. It reads the test data and writes a cleaned copy,
and it learns nothing, so it may touch the test half. Fitting may not.

The same rule covers the choice of the bad component. If you pick the component by
correlating against the test half, you have used test labels to choose a
preprocessing step. Choose it on train, freeze it, and report the test number once.

This is also why the demo uses a known blink template instead of a real EOG
channel. The template is a property of the synthetic data, available for both
halves, and it plays the role of an EOG channel that was recorded with the EEG. On
real data you would use the EOG channel itself, taken from the training split.

## Part 4: The boundary leak of a zero-phase filter

`sosfiltfilt` runs the filter forward and then backward. The backward pass at
sample `n` reads samples to the right of `n`. When a recording is filtered as one
piece and only then split, a spike in the test half reaches samples in the train
half before the split happens.

The size of the effect depends on the filter. A 4 to 40 Hz band-pass at 250 Hz has
an impulse response that rings for tens of samples, so the leak is small but not
zero, and it is a function of test data. Two rules avoid it:

1. Split runs, sessions and subjects first, then filter each piece on its own.
2. Filter the continuous recording inside a piece, then epoch. Do not filter 500 ms
   epochs directly, because then every trial carries edge ringing at both ends.

Rule 2 and rule 1 look contradictory until you see the boundary. The edge of a
recording is a boundary you cannot avoid; the edge of a train and test split is a
boundary you create yourself. Filter within each side of the created boundary,
and accept the natural edge at the start and end of the recording.

## Part 5: Lecture output

Create `ica_and_edge_demo.py`. Part A builds four hidden sources, a 10 Hz rhythm,
a 16 Hz rhythm, white noise and 180 microvolt blinks, mixes them into four
channels with the blink weight largest on Fz, and runs the train-only ICA recipe.
The 1 Hz high-pass is applied to each half separately, before the split is used:

```python
sos_highpass = butter(N=4, Wn=1.0, btype="highpass", fs=SFREQ, output="sos")
train_volts = sosfiltfilt(sos_highpass, eeg_volts[:, :SPLIT], axis=-1)
test_volts = sosfiltfilt(sos_highpass, eeg_volts[:, SPLIT:], axis=-1)
```

Part B puts one 100 microvolt spike at sample 505 of a 1000-sample zero signal. The
train half is samples 0 to 499 and contains nothing. Filtering the whole recording
and then splitting leaks part of the spike into the train half; splitting first and
filtering the train half alone leaves it at zero.

Run it:

```bash
python ica_and_edge_demo.py
```

```text
Part A, ICA fitted on the train half only
  Recording: 20 s at 250 Hz, 4 channels, 5000 samples
  ICA fitted on samples 0 to 2499, applied to samples 2500 to 4999
  n_components=4, random_state=42, 1 Hz high-pass on each half first

  IC    | correlation with the true blink on TRAIN
  ------+---------------------------------------
  IC0   |                                  0.772  <- excluded
  IC1   |                                  0.000
  IC2   |                                  0.001
  IC3   |                                  0.016

  Fz blink correlation on TEST, before applying ICA:  0.764
  Fz blink correlation on TEST, after applying ICA:   0.001

  The largest train correlation is the blink component. It was chosen on
  the train half alone, so the drop above is a test-set result and not a
  fit to the data being scored.

Part B, one spike in the test half
  Signal: 1000 zeros, with a single 100 uV spike at sample 505.
  The train half is samples 0 to 499 and holds no spike at all.

  Order of operations                 | max |train| (uV)
  ------------------------------------+-----------------
  filter whole recording, then split  |             3.89
  split first, then filter train half |             0.00

  The leaked train half has 135 samples above 0.01 uV that came from
  a spike it never contained. Split first and the train half is exactly
  zero. That is the rule, and it applies at every run and subject boundary
  a decoder sees, not only at the one in the figure.

Wrote ica_and_edge_demo.png
```

### Reading the output

The four IC rows are the whole of Part A. IC0 correlates at `0.772` with the true
blink on the train half, and the next three are at `0.000`, `0.001` and `0.016`.
Separation is that clean because the synthetic sources are independent by
construction and the blink is large. On real data the winner is usually in the
0.5 to 0.8 range and the runner-up is not always near zero.

The test pair is the number that matters. Before removal the Fz blink correlation
on the unseen half is `0.764`; after the frozen ICA it is `0.001`. The component
was chosen without looking at the test half, so this is an honest held-out result.
If you had fitted on the combined recording, the same number would look good and
would mean less.

Part B is smaller and just as important. The leaky order puts `3.89` microvolts
into a train half whose true value is zero, and `135` train samples move by more
than 0.01 microvolts. The correct order puts `0.00` there, exactly, because the
train half was filtered without ever reading the spike. The absolute size is tiny,
which is the point: a leak does not have to be large to be real, and a decoder that
is scored once will not show it.

## Part 6: The warning you will see

MNE prints this on the first ICA fit:

```text
RuntimeWarning: The data has not been high-pass filtered. For good ICA
performance, it should be high-pass filtered (e.g., with a 1.0 Hz lower bound)
before fitting ICA.
```

The demo did high-pass at 1 Hz, with SciPy, before building the `Raw`. MNE checks
`raw.info["highpass"]`, and that field is still 0 because a manual `sosfiltfilt`
does not update it. The warning is about bookkeeping, not about the data. Two ways
to silence it: filter with `raw.filter(l_freq=1.0, h_freq=None)`, which updates
`info`, or pass the array through SciPy and accept the warning. Both are correct.
Do not switch to unfiltered data just to make the message go away.

The same applies to `FutureWarning` messages from MNE about deprecated names. Read
the message, decide whether it changes the result, and move on. A warning is not an
error, but it is also not noise to ignore without reading.

## Part 7: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| ICA fit takes minutes or never converges | No high-pass, or far more channels than samples | High-pass at 1 Hz, reduce `n_components` |
| Every component correlates with the blink | Blink is in every channel with the same weight | Check the montage, a common-mode blink is not separable |
| Excluded component removes the mu rhythm too | Component mixed blink and rhythm | Exclude less, or high-pass lower and refit |
| Test correlation already low before removal | You correlated against the wrong channel or the wrong time base | Correlate Fz against Fz, and align sample 0 |
| Test correlation does not drop | `ica.exclude` was set after `apply`, or ICA was refit on test | Set exclude first, then apply the frozen object |
| Two runs differ | `random_state` not fixed | Pass `random_state=42` |
| `raw` changed after `apply` | `ica.apply` works in place | `ica.apply(raw.copy())` |
| Leak is zero even in the leaky order | Spike placed before the split, or the split is at the spike | Put the spike clearly inside the test half |
| `n_samples_` larger than the train length | ICA was fitted on train plus test | Fit on the train split only |

The first row is the one that costs the most time. ICA on 64 channels with a 1 Hz
high-pass and 5 minutes of data is still a few seconds. ICA on the same data with
no high-pass can run for minutes and return components that are drift.

## Part 8: Checkpoint

```text
[ ] You can name the artifact that ICA removes best, and one it does not
[ ] You can explain in one sentence what the unmixing matrix W does
[ ] You know why ICA is fitted after the 1 Hz high-pass
[ ] You can say why fitting on train plus test is spatial leakage
[ ] You can choose ica.exclude on train and apply it to test
[ ] You can explain the backward pass of sosfiltfilt in one sentence
[ ] You can state both split rules without looking
[ ] ica_and_edge_demo.py prints the two tables shown above
[ ] exercises.py prints 10/10 PASS
```

## Part 9: Exercises

The folder contains `exercises.py` with three exercises and ten checks:

```bash
python exercises.py
```

1. **Classify the artifacts.** Fill a dict that maps a slow frontal deflection to
   `"EOG"`, a broadband high-frequency burst to `"EMG"`, and a regular sharp pulse
   to `"ECG"`. The checker reads the dict, so the keys must match.
2. **Measure the boundary leak.** Write `measure_boundary_leak(sfreq)` that puts a
   100 microvolt spike at sample 505, filters the whole signal, and compares the
   maximum in the first 500 samples with the maximum when the train half is
   filtered alone. It returns `(leaked_max, clean_max)`.
3. **Train-only ICA.** Write `fit_and_apply_train_ica(raw_train, raw_test,
   blink_ref_train)` that fits ICA on `raw_train`, picks the component with the
   highest absolute correlation against `blink_ref_train`, sets `ica.exclude`, and
   returns `(bad_ic, cleaned_test_raw)`. The checker confirms the test `Raw` was
   not modified in place and that the blink correlation dropped by at least 0.5.

Two more with no automatic check:

- Replace the correlation rule with `ica.find_bads_eog(raw_train)` and compare the
  component it picks. If the two disagree, plot both components and say which one
  looks like a blink.
- Move the spike from sample 505 to sample 500, exactly on the boundary, and to
  sample 999, at the far end. Measure the leak both times. Explain why one is
  larger than the other.

## Part 10: What comes next

L3.5 takes the cleaned recording and cuts it into trials. Events become rows, the
baseline is corrected, peak-to-peak rejection drops the trials that are still too
large, and the kept trials are averaged into an ERP. The same epochs, in the shape
`(trials, channels, time)`, are what L3.6 turns into features and what Phase 4
classifies. The split discipline from this lecture carries through all of it.
