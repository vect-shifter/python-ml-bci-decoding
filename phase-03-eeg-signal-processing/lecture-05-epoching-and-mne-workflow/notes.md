# L3.5: Epoching and the MNE Workflow

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.5` | ~3 hours (1 hour reading, 2 hours hands-on)

**Topics:** events and event codes, `mne.Epochs`, baseline correction, peak-to-peak rejection, averaging into an ERP, extracting `(trials, channels, time)` arrays
**Expected output:** `epochs_and_erp.py` printing a kept-trial table and writing one two-panel figure, and ten solved checks in `exercises.py`
**Requires:** [L3.4 Artifacts, ICA and temporal leakage](../lecture-04-artifacts-ica-and-temporal-leakage/notes.md). You need a cleaned recording and the split rule that keeps ICA on the training side.
**Next:** [L3.6 EEG feature extraction](../lecture-06-eeg-feature-extraction/notes.md)

## What this lecture is

The step that turns a recording into a table. A continuous signal is cut into
fixed windows, one per event, so that trial 1 in every subject and every condition
starts at the same moment relative to the stimulus. MNE calls the result an
`Epochs` object, and almost everything after this lecture works on either that
object or the 3D array inside it.

Three operations happen while the windows are cut. Baseline correction subtracts
the mean of a quiet pre-stimulus window from every channel. Peak-to-peak rejection
drops the trials whose amplitude is larger than a threshold. Averaging over the
kept trials produces the ERP. The lecture does all three on a synthetic P300 and
prints the numbers so you can check them against the truth.

## Why we do it now

L3.3 removed drift and hum, and L3.4 removed blinks. The result is a signal that is
clean in the frequency sense and the spatial sense, but still continuous. A
classifier cannot use a continuous recording: it needs rows, where row `i` is one
trial and the columns are the same channels and time points for every row. Cutting
the recording is how those rows appear.

The order is also fixed now. Split, filter, ICA, epoch, reject. Epoching comes
after cleaning because filtering 500 ms epochs directly rings at both ends, and
rejection comes after epoching because the threshold is defined on a window, not on
a recording. L3.4 measured what happens when the first two are swapped.

## What you can do after this lecture

- Build an MNE events array with the sample index, the previous value and the
  event code.
- Cut `-0.2` to `0.8` second epochs with `mne.Epochs` and explain both numbers.
- Apply baseline correction over a window you choose and verify the mean is zero.
- Reject trials with a peak-to-peak threshold given in microvolts.
- Average trials into an ERP and say why the noise falls by `1 / sqrt(N)`.
- Extract `X` of shape `(trials, channels, time)` and integer labels `y` in the
  same order.
- Explain why a rejected trial must be dropped from `y` as well as from `X`.

## Where it leads

L3.6 computes band power and covariance matrices on the `X` produced here, and
L3.7 makes those covariance matrices well conditioned. Phase 4 fits classifiers on
exactly this shape. If the baseline is wrong or a label is off by one row, every
number after this lecture is wrong in a way that is hard to trace back, so the
checks here are worth the time.

---

## Part 1: Events, the index that ties a sample to a stimulus

MNE stores events as an integer array with three columns:

```text
[sample_index, previous_value, event_code]
```

The first column is the sample at which the event happened, counted from the start
of the recording. The second column is the value the trigger had just before the
event, and it is `0` for a plain recording with no trigger channel. The third
column is the code you care about: `1` for target, `2` for standard, and so on.

The codes are arbitrary integers. What matters is that `event_id` maps a name to
the same integer:

```python
EVENT_ID = {"target": 1, "standard": 2}
```

If the events array says `1` and `event_id` says `{"target": 2}`, the labels are
swapped and every result after this point is inverted. This is the most common
silent error in the lecture.

Events usually come from the recording itself, through a stim channel or an
annotation file. The exercise builds them by hand so the shape is visible:

```python
samples = np.arange(500, 500 + 40 * 500, 500)
codes = np.array([1 if index % 2 == 0 else 2 for index in range(40)])
events = np.column_stack([samples, np.zeros(40, dtype=int), codes])
```

## Part 2: Cutting a window

`mne.Epochs` takes the continuous `Raw`, the events, the mapping, and two times:

```python
epochs = mne.Epochs(
    raw,
    events=events,
    event_id=EVENT_ID,
    tmin=-0.2,
    tmax=0.8,
    baseline=(-0.2, 0.0),
    reject=dict(eeg=150e-6),
    preload=True,
    verbose=False,
)
```

`tmin` and `tmax` are seconds relative to the event sample, so `-0.2` keeps 200 ms
before the stimulus and `0.8` keeps 800 ms after. At 250 Hz that is 50 samples
before, 200 samples after, and 251 samples in total counting the sample at zero.

Three arguments in that call deserve a line each.

`baseline=(-0.2, 0.0)` corrects each trial and each channel by subtracting the mean
over the window. The window should sit before the response and should not contain
the artifact you are looking for.

`reject=dict(eeg=150e-6)` rejects a trial when the peak-to-peak amplitude of any
EEG channel exceeds 150 microvolts. MNE wants volts, so the threshold is converted
once, at the call, not inside the loop.

`preload=True` loads the data into memory now rather than lazily. It makes
`epochs.get_data()` cheap and deterministic, and it is what most pipelines use.

`Epochs` also drops any event whose window would run past the end of the
recording. If you ask for 40 events and get 39 with no rejection message, check the
last event time against the recording length.

## Part 3: Baseline correction

Every trial carries a constant offset from the electrode, the amplifier and the
slow drift that survived filtering. Baseline correction removes it by subtracting
the mean of the pre-stimulus window from that trial and channel:

```text
x_corrected[t] = x[t] - mean(x[baseline_window])
```

After this, the average over the baseline window is exactly zero for every channel
and every trial. That is what the checker for exercise 2 measures: it does not
care about the shape of the signal, only that the baseline mean is below a
microvolt.

Two rules follow from the formula. First, the baseline window must be in the data
you kept, so `(-0.2, 0.0)` requires `tmin=-0.2` or earlier. Second, do not put the
response inside the baseline, or the correction subtracts part of the effect you
are trying to measure. For a P300 at 300 ms, `(-0.2, 0.0)` is safe. For an early
component at 80 ms, `(-0.2, 0.0)` still works, but a baseline that runs to 100 ms
would not.

## Part 4: Peak-to-peak rejection

The threshold is on the range of the trial, `max - min`, not on its standard
deviation. A single movement spike raises the peak-to-peak range of the whole trial,
which is exactly the behaviour you want: one bad sample is enough to drop the
trial.

The units are the trap. MNE stores EEG in volts, so `reject=dict(eeg=150e-6)` is
150 microvolts. Writing `150` means 150 volts and rejects nothing. Writing
`150e-6` twice, once as volts and once converted again, rejects everything.

Rejection is also where the trial count changes. If 40 events go in and 38 come
out, two trials were dropped, and `y` must have 38 entries too. The labels come
from the kept events, not from the original list:

```python
X = epochs.get_data()
y = epochs.events[:, -1]
```

`epochs.events` is the events array after rejection, so it is already aligned with
`X`. Rebuilding `y` from the original 40 codes is the classic off-by-two error, and
it is silent: the shapes still fit if you happen to drop two.

## Part 5: Averaging and the square root of N

An ERP is the mean of the kept trials for one condition:

```python
evoked_target = epochs["target"].average()
```

Averaging works because the signal is the same in every trial and the noise is not.
If the noise has standard deviation `sigma` and the trials are independent, the
mean of `N` trials has standard deviation `sigma / sqrt(N)`. With 12 microvolts of
noise and 19 trials, the averaged trace carries about `2.75` microvolts of noise,
which is small enough for a 15 microvolt effect to show.

The rule has limits. Averaging 19 trials does not reduce a blink that is present in
every trial, because that part is signal as far as the average is concerned. It
also does not help if the trials are correlated, which happens when they come from
the same short recording. And it costs trials: every rejected trial lowers `N` and
raises the noise floor, which is why rejection thresholds are not set tighter than
they need to be.

## Part 6: Lecture output

Create `epochs_and_erp.py`. It builds 90 seconds of four-channel noise at 250 Hz,
places 40 events two seconds apart with alternating target and standard codes,
injects a 15 microvolt P300 at 300 ms on Pz for the target trials, and corrupts two
trials with a 260 microvolt spike. Then it cuts `-0.2` to `0.8` second epochs,
corrects the baseline, rejects at 150 microvolts peak-to-peak, and averages.

Run it:

```bash
python epochs_and_erp.py
```

```text
Recording: 90 s at 250 Hz, 4 channels, 22500 samples
Events: 40, 2 s apart, alternating target and standard

Epochs: 40 events, 38 kept, 2 rejected
  tmin -0.2 s, tmax 0.8 s, 251 samples per epoch
  baseline -0.2 to 0.0 s, reject 150 uV peak-to-peak
  X shape (38, 4, 251), y shape (38,)

  Condition  |  Kept |  Pz at 300 ms (uV)
  -----------+-------+-------------------
  target     |    19 |              14.94
  standard   |    19 |              -2.81

  target minus standard at 300 ms:  17.75 uV
  Pz peak of the target ERP: 20.14 uV at  304 ms

  12 uV of background noise per trial, 19 trials averaged,
  so the average carries about 2.75 uV of noise. The 15 uV
  injection is what survives the average, which is the whole point of ERP
  averaging: the signal adds up, the noise shrinks by 1 / sqrt(N).

Wrote erp_comparison.png
```

### Reading the output

Start with the counts. Forty events went in, two trials were rejected, 38 came out.
The two rejected trials are the ones with the 260 microvolt spike, and both
conditions are back to 19 trials, so rejection did not bias the comparison. If one
condition had 17 and the other 21, the spike would have hit one side twice, which
is what random noise does on small data.

The shape line is the contract for everything that follows. `X` is
`(38, 4, 251)` and `y` is `(38,)`. A model sees 38 rows, each with four channels and
251 time samples, and one label per row. If your shape is `(38, 251, 4)`, the array
was transposed somewhere. If `y` has 40 entries, the labels came from the original
events.

The amplitude line is the result. At 300 ms, Pz is `14.94` microvolts for the target
and `-2.81` for the standard, a difference of `17.75`. The injected bump was 15
microvolts, and the measured value is close to it because the baseline is clean and
the noise averaged down. The target ERP peaks at `20.14` microvolts at `304` ms,
which is where the noise put the maximum, four milliseconds after the true centre.
That offset is normal on 19 trials and is a reminder that the peak latency of an
ERP is itself a noisy estimate.

The standard condition is not exactly zero. It is `-2.81` microvolts, which is
about the size of the averaged noise floor. That is the correct behaviour: no
injected bump, no effect, and a residual consistent with `12 / sqrt(19)`.

## Part 7: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: events must be of shape (n, 3)` | Built `(n, 2)` or a list of times | Add the zero column, cast to int |
| `len(epochs)` smaller than expected, no rejection | Last event too close to the end of the recording | Extend the recording or drop the last event |
| `y` has 40 entries and `X` has 38 rows | Labels taken before rejection | `y = epochs.events[:, -1]` |
| Every trial rejected | Threshold given in volts as `150` | `reject=dict(eeg=150e-6)` |
| No trial rejected | Threshold converted twice, or in millivolts | Convert once, from microvolts |
| Baseline mean is not zero | Baseline window outside `tmin` to `tmax` | `tmin=-0.2` with `baseline=(-0.2, 0.0)` |
| P300 is negative | Target and standard swapped | Check `event_id` against the event codes |
| Both conditions look the same | Averaged all epochs, not `epochs["target"]` | Index by the `event_id` name |
| `RuntimeWarning: filter_length is longer than the signal` | Filtered the epochs instead of the recording | Filter the raw, then epoch |
| X shape is `(38, 251, 4)` | Transposed the array | `epochs.get_data()` returns channels before time |

The fourth row is the one to check first when the epoch count is zero. A threshold
of `150` is not a tight threshold, it is 150 volts, and no EEG trial reaches it.

## Part 8: Checkpoint

```text
[ ] You can say what the three columns of an events array mean
[ ] You know what tmin and tmax are measured from
[ ] You can explain baseline correction in one sentence
[ ] You know why reject thresholds are in volts in the MNE call
[ ] You can say why y must come from the kept events
[ ] You can predict the shape of X for a given event and window
[ ] You can explain why noise falls by 1 / sqrt(N)
[ ] epochs_and_erp.py prints the table shown above
[ ] exercises.py prints 10/10 PASS
```

## Part 9: Exercises

The folder contains `exercises.py` with four exercises and ten checks:

```bash
python exercises.py
```

1. **Events array.** Write `make_events_array(sample_indices, event_codes)` that
   returns an integer `(n_events, 3)` array with the sample index, a zero column,
   and the code.
2. **Epochs.** Write `create_clean_epochs(raw, events, event_id, reject_uv=150.0)`
   that returns baseline-corrected epochs from `-0.2` to `0.8` seconds with
   peak-to-peak rejection. The checker confirms 38 of 40 trials survive, the
   baseline mean is zero, and the time axis is correct.
3. **Measure the ERP.** Write `compute_p300_difference(epochs, ch_name="Pz",
   target_time=0.30)` that averages each condition, finds the sample nearest
   `target_time`, and returns `(target_uv, standard_uv)` in microvolts.
4. **Machine learning arrays.** Write `extract_ml_arrays(epochs)` that returns
   `X` of shape `(38, 4, 251)` and `y` of shape `(38,)` taken from the kept
   events, in the same order.

Two more with no automatic check:

- Vary the rejection threshold over `100, 150, 200, 260` microvolts and plot the
  number of kept trials against the threshold. Find the smallest threshold that
  still keeps 38, and explain why a threshold just above the artifact is better
  than a very loose one.
- Move the baseline from `(-0.2, 0.0)` to `(0.0, 0.2)` and recompute the target
  amplitude. Explain the change. This is the mistake that makes a P300 shrink or
  turn negative in a real analysis.

## Part 10: What comes next

L3.6 turns `X` into features. Band power per channel, Hjorth parameters from the
time domain, and one covariance matrix per trial are all computed on the array this
lecture produced, and L3.7 shows why the short-trial covariance needs shrinkage
before it can be inverted. Phase 4 fits the classifier on those features, with the
same train and test split that has been the rule since L3.4.
