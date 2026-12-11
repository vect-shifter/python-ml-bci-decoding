# L3.3: Digital Filtering

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.3` | ~3 hours (1 hour reading, 2 hours hands-on)

**Topics:** what a filter removes and why, FIR versus IIR, the 4 to 40 Hz band-pass, a 50 or 60 Hz notch, zero-phase `sosfiltfilt`, edge effects
**Expected output:** `filter_before_after.py` writing one two-panel figure and printing a three-row power table, and eleven solved checks in `exercises.py`
**Requires:** [L3.2 Frequency bands and the sensorimotor rhythm](../lecture-02-frequency-bands-and-smr/notes.md). You need delta through gamma, and Welch band power.
**Next:** [L3.4 Artifacts, ICA and temporal leakage](../lecture-04-artifacts-ica-and-temporal-leakage/notes.md)

## What this lecture is

The first thing that happens to a raw recording. Filtering removes the parts of
the signal that are not brain activity and cannot be modelled away: slow drift
from sweat and movement, and mains hum from the room. It is the only step in the
pipeline that touches every sample, and it is where a beginner's first plot turns
from an unreadable wave into something with visible rhythms.

The lecture covers two filters, a 4 to 40 Hz band-pass and a 50 Hz notch, and one
design decision, whether to run the filter forward only or forward and backward.
The output is a figure showing the same four seconds before and after, plus a
three-row table of measured power at 1, 10 and 50 Hz.

## Why we do it now

L3.2 measured band power on a clean signal. Real recordings are not clean. A
single electrode on a resting subject carries tens of microvolts of drift that
dwarfs the 10 to 15 microvolt mu rhythm, and 50 Hz hum can be stronger than the
rhythm you are trying to detect. Nothing downstream works until that is gone.

The order also matters. Filtering comes before epoching, before ICA, before
feature extraction. Every later lecture assumes a signal that has already been
band-limited, and L3.4 shows what goes wrong when the filter is applied at the
wrong point in that sequence.

## What you can do after this lecture

- Explain what a band-pass and a notch each remove, and pick cut-offs for a
  motor imagery pipeline.
- Choose between an FIR and an IIR filter and give one reason.
- Apply a zero-phase filter with `sosfiltfilt` and explain why it is not causal.
- Read a power spectrum and say which peaks survived and which did not.
- Measure how much power a filter kept at a given frequency.
- Explain the failure that `filtfilt` causes across a train and test boundary, in
  one sentence, before L3.4 makes it concrete.

## Where it leads

L3.4 removes artifacts that live inside the passband, where a filter cannot help,
and measures the boundary leakage that this lecture's `filtfilt` creates. L3.5
epochs the filtered recording. Phase 4 band-passes into narrower bands before
computing covariance matrices, because covariance in the 8 to 30 Hz band is what
CSP and Riemannian classifiers expect.

---

## Part 1: Two things that are not brain activity

A raw EEG trace is dominated by sources that have nothing to do with cortex.

**Slow drift, below about 1 Hz.** Sweat, electrode movement, and the amplifier's
own slow settling produce waves of 100 microvolts and more. The neural signal is
10 to 40 microvolts. On a plot, the drift is the whole trace and the brain is a
ripple on top of it.

**Mains hum, at 50 or 60 Hz.** Every cable in the room is an antenna. The
recording picks up the power line, and the amplitude depends on the grounding, not
on the subject. In Pakistan, Europe, and most of Asia the frequency is 50 Hz; in
North America it is 60 Hz.

Muscle activity is the third big source, and it is broadband from 20 Hz upwards.
A band-pass helps with the part above 40 Hz and not with the part inside the band,
which is L3.4's problem.

The standard motor imagery recipe:

```text
band-pass   4 to 40 Hz     keeps theta, alpha, mu, beta
notch       50 Hz          removes mains, if it is inside the passband
```

Some pipelines use 8 to 30 Hz instead, which is stricter and throws away delta and
theta. Both are defensible. The 4 to 40 Hz band keeps the P300 shape intact for
L3.5 and removes everything that is clearly not neural.

## Part 2: FIR versus IIR

Two families of digital filter.

| Property | FIR, finite impulse response | IIR, infinite impulse response |
| :--- | :--- | :--- |
| Stability | Always stable | Stable if designed correctly, can misbehave at high order |
| Phase | Exactly linear, so no waveform distortion | Non-linear unless run forward and backward |
| Cost | Needs many coefficients for a sharp cut-off | Very few coefficients, cheap |
| In MNE | `raw.filter(method="fir")`, the default | `raw.filter(method="iir")` |
| Good for | Offline analysis, published results | Real-time BCI, embedded hardware |

The practical rule for this course: use FIR for offline analysis, because MNE's
default is FIR and linear phase means your ERP peaks stay where they were. Use IIR
when the cost matters, which is a real-time system or a very long recording.

The band-pass in this lecture is a Butterworth, which is IIR, because it is the
shortest to write and the phase problem is solved by `filtfilt`.

## Part 3: Zero-phase filtering

A filter that runs forward in time delays the signal. A 300 ms peak comes out at
340 ms. In an ERP study that moves the component you are measuring, and in a
decoder it smears the timing across trials.

`scipy.signal.filtfilt` runs the filter twice: forward, then backward over the
reversed signal. The forward pass introduces a delay, the backward pass introduces
the opposite delay, and the two cancel. The result has zero phase shift and every
peak stays at its original timestamp.

```python
from scipy.signal import butter, sosfiltfilt

sos = butter(N=4, Wn=[4.0, 40.0], btype="bandpass", fs=250.0, output="sos")
eeg_bp = sosfiltfilt(sos, eeg_raw, axis=-1)
```

Two details worth knowing.

`output="sos"` returns second-order sections instead of the `(b, a)` polynomial
form. For a filter order above about four, the polynomial form loses numerical
precision and the filter can behave badly. Always use `sos` for Butterworth.

`axis=-1` says the time axis is the last one, which it is for `(channels, time)`
and for `(trials, channels, time)`. Without it, `sosfiltfilt` filters along axis 0
and quietly produces nonsense.

The notch is narrow and low order, so the `(b, a)` form is fine:

```python
from scipy.signal import iirnotch, filtfilt

b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=250.0)
eeg_clean = filtfilt(b_notch, a_notch, eeg_bp, axis=-1)
```

`Q` controls the width. Higher `Q` makes a narrower notch, which removes 50 Hz and
leaves 49 and 51 alone. `Q=30` gives a width of about 1.7 Hz.

### The same thing in MNE

```python
raw_clean = raw.copy()
raw_clean.filter(l_freq=4.0, h_freq=40.0, verbose=False)
raw_clean.notch_filter(freqs=50.0, verbose=False)
```

MNE filters **in place**. `raw.copy()` is not optional, and forgetting it
modifies the object every later step will read.

## Part 4: The cost of looking both ways

`filtfilt` needs samples from both sides of every output point. At the very start
and very end of a recording there are no samples on one side, so SciPy pads the
signal, and the padding creates a transient. This is audible in the data: the
first and last few hundred milliseconds of a filtered recording are unreliable.

Two consequences, and L3.4 measures the second one:

1. Filter the continuous recording, then epoch. Never filter 500 ms epochs
   directly, or every trial carries edge ringing at both ends.
2. Never filter across a train and test boundary. The backward pass of the test
   segment reaches into the training segment and moves energy there before the
   split, which is temporal leakage.

## Part 5: Lecture output, before and after

Create `filter_before_after.py`. It builds four seconds of a single channel from
known components, so you can check the filter against the truth:

```python
slow_drift = 80.0 * np.sin(2 * np.pi * 1.0 * TIMES)
mu_signal = 15.0 * np.sin(2 * np.pi * 10.0 * TIMES)
mains_hum = 35.0 * np.sin(2 * np.pi * 50.0 * TIMES)
noise = rng.normal(0.0, 4.0, size=TIMES.size)
raw_sig = slow_drift + mu_signal + mains_hum + noise
```

Then the two filters, a measurement function, and a two-panel figure.

Run it:

```bash
python filter_before_after.py
```

```text
Signal: 4 s at 250 Hz, 1000 samples
Components: 1 Hz drift at 80 uV, 10 Hz mu at 15 uV, 50 Hz hum at 35 uV,
plus white noise with a standard deviation of 4 uV.

Band         |    Raw power |  Clean power |     Kept
------------------------------------------------------
1 Hz drift   |       3213.5 |       0.0215 |    0.00%
10 Hz mu     |        114.5 |     114.4453 |   99.99%
50 Hz hum    |        629.7 |       0.0009 |    0.00%

Raw peak-to-peak:    258.28 uV
Clean peak-to-peak:   47.12 uV
The 80 uV slow wave dominated the raw trace. After filtering, the
trace is the 10 Hz rhythm plus the surviving part of the noise, over
a peak-to-peak of 47 uV rather than 258.

Wrote filter_before_after.png

The spectrum is the part to read carefully. The 10 Hz peak loses a
little height at its skirts, because the high-pass corner is 4 Hz and
the low-pass corner is 40 Hz, but its centre survives. Everything above
40 Hz is gone, including the muscle band, and the notch removes 50 Hz
without touching 48 or 52.
```

### Reading the output

The three rows are the whole lecture.

At 1 Hz the filter kept `0.00 percent` of the original power. The band-pass starts
at 4 Hz, so a 1 Hz wave is far outside it and is removed completely, not
attenuated slightly.

At 10 Hz the filter kept `99.99 percent`. This is the number to be suspicious
about: a filter with a 4 Hz high-pass corner should leave 10 Hz untouched, and it
did. If your number is 60 percent, the corners are wrong, or you filtered along
the wrong axis, or you applied the notch at 10 Hz by mistake.

At 50 Hz the notch kept `0.00 percent`. The band-pass would have removed it anyway,
because 50 Hz is above the 40 Hz corner. The notch exists for the cases where the
passband reaches 50 Hz, which is common in research on gamma or on high-frequency
activity.

Peak-to-peak is the honest summary. The raw trace spans 258 microvolts, almost all
of it drift. The filtered trace spans 47, which is the 15 microvolt rhythm plus
the part of the white noise that survived the band and the notches. The rhythm is
now visible, and that is why the filter exists.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Signal looks inverted or scrambled | Filtered along axis 0 | `axis=-1` for time |
| `ValueError: Wn must be 2 elements` | Band-pass designed with one cut-off | `Wn=[4.0, 40.0]` with `btype="bandpass"` |
| `ValueError: Wn must be below Nyquist` | High cut above `sfreq / 2` | 40 Hz needs `sfreq` above 80 Hz, which is always true |
| Output is NaN near the edges | Filter order too high for the segment length | Shorter filter, or more samples |
| `RuntimeWarning: filter_length is longer than the signal` | MNE FIR length exceeds a short segment | Filter the continuous recording, not 4 s at a time |
| `raw` changed after calling `.filter()` | MNE filters in place | `raw.copy()` first |
| Mu rhythm disappeared | High-pass corner set to 15 Hz by habit | Use 4 Hz, or 8 Hz for a strict SMR band |
| Phase shift of a few samples | Used `lfilter` or `sosfilt` | Use `filtfilt` or `sosfiltfilt` |
| Spectrum has a hole at 50 Hz but the notch is off | The band-pass already cut it | Expected when `h_freq` is below 50 |

The `RuntimeWarning` in the table is the one you will meet first. MNE's default FIR
filter is about 6.6 seconds long at 250 Hz, so filtering a 4-second segment warns
and distorts. The fix is the one rule from Part 4: filter the recording, then cut.

## Part 7: Checkpoint

```text
[ ] You can name the two sources a 4 to 40 Hz band-pass removes
[ ] You know why the notch frequency depends on the country
[ ] You can choose FIR or IIR with a reason
[ ] You can explain zero phase in one sentence
[ ] You know why output="sos" is safer than (b, a)
[ ] You can measure how much power survived at any frequency
[ ] You filter a copy, not the original, when using MNE
[ ] filter_before_after.py prints the table shown above
[ ] exercises.py prints 11/11 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and eleven checks:

```bash
python exercises.py
```

1. **Band-pass.** Write `bandpass_filter(data, sfreq, l_freq=4.0, h_freq=40.0)`
   with `butter(..., output="sos")` and `sosfiltfilt`. The checker verifies the
   shape, that 1 Hz is gone, and that 10 Hz survived.
2. **Notch.** Write `notch_filter(data, sfreq, notch_freq=50.0, q=30.0)` with
   `iirnotch` and `filtfilt`, and confirm 50 Hz is removed.
3. **Pipeline.** Chain the two and confirm that drift and hum are both gone and
   the mu rhythm is still there.
4. **MNE object.** Write `filter_mne_raw(raw)` that copies, band-passes, notches,
   and returns the copy. The checker verifies the original is untouched.

Two more with no automatic check:

- Sweep the high-pass corner over `0.5, 2, 4, 8, 15` Hz and measure how much 10 Hz
  power survives each time. Plot survival against corner frequency and find where
  the rhythm starts to be cut.
- Apply `sosfiltfilt` to a 4-second segment and to the same segment padded with
  10 seconds of neighbours on each side. Compare the first 200 ms. Explain which
  one you would trust and why the difference is the edge effect from Part 4.

## Part 9: What comes next

L3.4 handles what filtering cannot. A blink is 1 to 5 Hz, which sits inside the
passband, and it is 10 times larger than the signal. Separating it needs a spatial
method, ICA, and fitting ICA on the wrong data creates the other kind of leakage.
The lecture ends by measuring the `filtfilt` boundary effect you have just read
about.
