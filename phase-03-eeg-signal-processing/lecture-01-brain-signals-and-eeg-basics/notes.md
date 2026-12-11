# L3.1: Brain Signals and EEG Basics

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.1` | ~2.5 hours (1.5 hours reading, 1 hour hands-on)

**Topics:** where the EEG voltage comes from, microvolts, the 10-20 electrode system, sampling rate and Nyquist, montages, MNE `Info` and `RawArray`
**Expected output:** `raw_eeg_plot.py` saving a channel layout and a six-channel trace, and nine solved checks in `exercises.py`
**Requires:** Phase 0 for Python, and Phase 2 is helpful but not required. Install the EEG stack first: `python -m pip install -r requirements.txt`. MNE is the library in this phase.
**Next:** [L3.2 Frequency bands and the SMR](../lecture-02-frequency-bands-and-smr/notes.md)

## What this lecture is

The physical and practical basics of the signal this whole course decodes. Where
the voltage on the scalp comes from, why it is measured in microvolts, what the
channel names mean, how often you have to sample it, and how to hold it in Python.
There is no machine learning here. The output builds a six-channel recording from
scratch, attaches real electrode positions, and draws it.

## Why we start Phase 3 here

Phase 2 gave you models that take a table of numbers. Real EEG is not a table: it
is a long, noisy voltage trace with a sampling rate, a channel order, and units
that will silently ruin your analysis if you get them wrong. Everything in this
phase, filtering, epoching, features, depends on the four facts in this lecture.

Units are the first trap. MNE stores volts. Most papers and most plotting code use
microvolts. A factor of one million is easy to lose and hard to notice, because a
signal in the wrong unit still looks like a signal.

## What you can do after this lecture

- Explain what EEG measures, and why it is not a recording of single neurons.
- Read any 10-20 channel name and say which lobe and hemisphere it covers.
- Convert between microvolts and volts without hesitating.
- Compute the Nyquist frequency and say whether a given signal will alias.
- Create an MNE `Info` object, attach a standard montage, and wrap an array in
  `RawArray`.
- Name the four things every EEG recording carries: data, sampling rate, channel
  names, and sensor positions.

## Where it leads

L3.2 turns the trace into frequency bands and shows the one rhythm this course
uses most, the sensorimotor rhythm. L3.3 and L3.4 handle artifacts and filtering,
where the sampling rate from this lecture decides what is possible. Phase 4 uses
the channel layout to build spatial filters, and Phase 5 feeds the same arrays to a
neural network.

---

## Part 1: Where the voltage comes from

An electroencephalogram records voltage differences between electrodes on the
scalp and a reference. That voltage comes from the brain, but not the way most
people imagine.

A single neuron firing produces a spike that is far too small to see at the scalp.
What you measure is the summed activity of tens of thousands of **pyramidal
neurons** in a patch of cortex, firing together. When they fire, ions move across
their membranes and the tissue around them becomes slightly negative or positive.
Because these neurons are aligned in parallel, their small fields add up instead
of cancelling, and the sum reaches the scalp.

Three consequences follow, and all of them matter later:

1. **You need synchrony, not just activity.** A million neurons firing at random
   times cancel out. EEG sees rhythms, not spikes.
2. **The skull blurs everything.** Current spreads as it passes through skin, bone,
   and cerebrospinal fluid. This is **volume conduction**: one source appears at
   several electrodes at once, with smaller amplitude further away. L3.2 and Phase
   4 both deal with the consequences.
3. **The signal is tiny.** Scalp EEG is roughly **10 to 100 microvolts**, written
   `uV`. One microvolt is one millionth of a volt.

Because the brain signal is tiny, the artifacts are huge. An eye blink produces
more than 100 microvolts at frontal electrodes, and a jaw clench can produce
several hundred. That is why artifact handling is a lecture of its own.

### Temporal and spatial resolution

| Property | EEG | What it means for BCI |
| :--- | :--- | :--- |
| Temporal resolution | milliseconds | a decoder can react within a fraction of a second |
| Spatial resolution | centimetres, blurred by the skull | you know roughly which region, not which column of cortex |
| Portability | a cap and an amplifier | usable outside a lab, unlike fMRI |
| Cost | low compared with imaging | the reason BCI research uses it so much |

The temporal resolution is why EEG suits real-time control. The spatial blur is why
spatial filtering, Phase 4, is such a big part of the field.

## Part 2: Channel names and the 10-20 system

Electrodes sit at standard positions so that a recording from one lab can be
compared with a recording from another. The 10-20 system places them at 10 or 20
percent of the distance between landmarks on the skull.

The name encodes two things: lobe and hemisphere.

**Letter, the lobe:**

| Letter | Region | What it is near | BCI relevance |
| :--- | :--- | :--- | :--- |
| `Fp`, `F` | frontal | planning, attention, eye movements | heavily contaminated by blinks |
| `C` | central | sensorimotor cortex | motor imagery, the main area for this course |
| `T` | temporal | auditory, language | less used in motor tasks |
| `P` | parietal | sensory integration | P300, attention |
| `O` | occipital | visual cortex | SSVEP, visual rhythms |

**Number, the hemisphere:**

- Odd numbers are left: `C3`, `P3`, `O1`, `Fp1`.
- Even numbers are right: `C4`, `P4`, `O2`, `Fp2`.
- `z` means midline, from the German *zentral*: `Fz`, `Cz`, `Pz`, `Oz`.

Motor imagery is the running example in this course. Imagine moving your right
hand and the mu rhythm over the **left** motor cortex, around `C3`, drops in power.
Imagine the left hand and `C4` drops. That is the signal Phase 4 decodes, and it is
why `C3`, `Cz`, and `C4` appear in almost every motor imagery paper.

### Why the names must be exact

MNE and most toolboxes look up electrode positions by name. A channel called `c3`
instead of `C3` will not find its position, and topomaps will fail or place it in
the wrong spot. When you load a public dataset, check the channel names before
anything else.

## Part 3: Sampling rate and Nyquist

An amplifier measures the voltage many times per second. That rate is `sfreq`,
measured in hertz. Common values in BCI are 250, 500, and 512 Hz, and some
research amplifiers go to 1000 Hz or more.

### The Nyquist limit

You can only represent frequencies up to half the sampling rate:

```text
f_nyquist = sfreq / 2
```

At 250 Hz, the highest frequency you can represent is 125 Hz.

If a signal contains a frequency above that limit, sampling does not fail
gracefully. The frequency **folds back** into the recorded range as a slower
oscillation that was never there. This is **aliasing**, and it cannot be undone
after recording, because the real frequency is gone.

```text
60 Hz line noise sampled at 80 Hz  ->  appears as a fake 20 Hz rhythm
```

`f_nyquist` at 80 Hz is 40 Hz. The 60 Hz signal is 20 Hz above the limit, so it
appears 20 Hz below it, at 20 Hz. Nothing in the recorded data reveals the mistake.

### The practical rules

1. **Sample at least twice the highest frequency you care about.** Brain rhythms
   relevant to BCI sit between 1 and 40 Hz, so 250 Hz is comfortable.
2. **Filter before you downsample.** Decimating from 1000 Hz to 250 Hz without an
   anti-aliasing low-pass filter folds everything above 125 Hz into your data.
   MNE's `resample` applies the filter for you; a naive slice `data[:, ::4]` does
   not.
3. **Check the rate of every file.** Datasets mix rates, and joining two
   recordings without resampling produces nonsense.

### How many samples is that

```text
samples = sfreq * duration_seconds
```

At 250 Hz, four seconds is 1000 samples per channel. A 288-trial motor imagery
recording of four seconds per trial is 288 * 1000 = 288000 samples per channel,
which is why nobody stores EEG as text.

## Part 4: Units, and the MNE trap

MNE stores EEG in **volts**. Papers, plots, and most documentation talk in
**microvolts**. The conversion is:

```text
1 uV = 1e-6 V
```

So a 20 microvolt signal is `20e-6` in volts, or `2e-5`.

OpenBCI, for example, reports values in microvolts. If you pass those numbers
straight into `RawArray`, MNE believes they are volts, and your signal becomes a
million times too large. Nothing crashes. Filtering still runs. The plot looks
fine because the axis rescales. The only symptom is that every amplitude you
report is wrong by six orders of magnitude.

The rule to memorise:

```python
data_volts = data_uv * 1e-6      # before MNE
data_uv = raw.get_data() * 1e6   # after MNE, for plotting or reporting
```

Several MNE functions return values in the unit of the data. `raw.get_data()`
returns volts. `raw.plot()` labels the axis in microvolts by convention. When in
doubt, print `raw.get_data().max()` and check the order of magnitude: brain data
should be around `1e-5` to `1e-4`, not `1e-1`.

## Part 5: MNE `Info`, montages, and `RawArray`

An MNE recording is more than an array. It is an array plus metadata:

```text
data:     (n_channels, n_times), in volts
sfreq:    samples per second
ch_names: one name per row
ch_types: "eeg", "eog", "stim", "misc"
montage:  3D position of each electrode on the head
```

`Info` holds everything except the data. A **montage** is the set of positions.

```python
import mne
import numpy as np

ch_names = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
sfreq = 250.0

info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
montage = mne.channels.make_standard_montage("standard_1020")
info.set_montage(montage)

data_volts = np.zeros((len(ch_names), 1000))
raw = mne.io.RawArray(data_volts, info, verbose=False)
print(raw)
```

`print(raw)` is worth reading once. It reports the channel count, the sampling
rate, the duration, and the memory the data occupies.

### Why the montage matters

Without positions, MNE cannot draw a topomap, cannot interpolate a bad channel, and
cannot compute a forward model. In Phase 4, spatial filters use the positions to
describe where the signal comes from, which is how a CSP pattern becomes a claim
about the motor cortex rather than a claim about column 7 of a matrix.

The `standard_1020` montage carries about 90 positions. If your channel list
contains a name that is not in the montage, `set_montage` warns and leaves that
channel without a position. Read those warnings.

### Channel types

| Type | Meaning | Example |
| :--- | :--- | :--- |
| `eeg` | scalp voltage | `C3` |
| `eog` | eye movement | `HEOG`, `VEOG` |
| `stim` | stimulus or trigger channel | `STI 014` |
| `misc` | anything else | respiration, temperature |

Trigger channels carry the event markers that let you cut the recording into
trials. Phase 3 keeps them as numbers, Phase 4 uses them to label epochs.

## Part 6: Lecture output, build and draw a recording

The script creates four seconds of synthetic EEG at 250 Hz on six channels. Each
channel is a 10 Hz alpha rhythm plus a 20 Hz beta rhythm plus noise, with a small
phase shift so the channels are not identical. It converts to volts, attaches the
10-20 montage, and saves two figures.

Create `raw_eeg_plot.py`:

```python
"""Synthetic 6-channel EEG on a 10-20 cap, plus the channel layout."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np

mne.set_log_level("ERROR")

ch_names = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
sfreq = 250.0
duration_sec = 4.0
n_times = int(sfreq * duration_sec)
times = np.arange(n_times) / sfreq

rng = np.random.default_rng(42)
data_uv = np.zeros((len(ch_names), n_times))
for idx in range(len(ch_names)):
    alpha = 18.0 * np.sin(2 * np.pi * 10.0 * times + idx * 0.4)
    beta = 7.0 * np.sin(2 * np.pi * 20.0 * times + idx * 0.7)
    noise = rng.normal(0, 5.0, size=n_times)
    data_uv[idx] = alpha + beta + noise

info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))
raw = mne.io.RawArray(data_uv * 1e-6, info, verbose=False)
```

Then the two figures, first the sensor layout, then the stacked traces. The
complete file in this folder prints a summary, saves `channels_layout.png`, and
saves `raw_eeg_plot.png`. Run it:

```bash
python raw_eeg_plot.py
```

```text
Channels: 6
Sampling rate: 250 Hz
Samples: 1000
Duration: 4.0 s
Peak amplitude: 38.3 uV

  Fz  peak  34.5 uV
  C3  peak  35.1 uV
  Cz  peak  33.9 uV
  C4  peak  35.7 uV
  Pz  peak  36.6 uV
  Oz  peak  38.3 uV

Saved channels_layout.png and raw_eeg_plot.png
```

### Reading the output

Every channel peaks between 33 and 39 microvolts. That is what the amplitude you
built in predicts: 18 plus 7 is 25 microvolts if the two rhythms line up, and
noise adds a few more. Nothing exceeds 50, which is the right order of magnitude
for scalp EEG.

If you forgot the `1e-6`, every number would be a million times larger and the
plot would look identical, because matplotlib rescales the axis. That is the trap
from Part 4, and it is why the exercises check amplitude rather than appearance.

The channel layout figure is the 10-20 cap seen from above. `Fz` at the top,
`Oz` at the bottom, `C3` on the left, `C4` on the right. Once you have seen it
once, channel names stop being arbitrary strings.

## Part 7: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Amplitudes around 1e4 instead of 1e-5 | Microvolts passed to MNE | Multiply by `1e-6` |
| `set_montage` warns that channels are missing | Name not in `standard_1020`, or wrong case | Fix the names, check the spelling |
| Topomap fails | No montage attached | `info.set_montage(...)` before plotting |
| Signal looks like noise at 3 Hz | Aliasing from a high-frequency source | Filter and resample properly |
| `ValueError` about data shape | Array is `(n_times, n_channels)` | Transpose: MNE wants channels first |
| Trigger channel missing from the plot | It is type `stim`, not `eeg` | Pick it explicitly |
| Timestamps drift between files | Different `sfreq`, joined without resampling | Resample to a common rate first |

## Part 8: Checkpoint

```text
[ ] You can explain why EEG needs synchronised activity to be visible
[ ] You can say what volume conduction is
[ ] You can name the lobe and hemisphere for F3, C4, Pz, O1
[ ] You can compute the Nyquist frequency for 250, 500 and 512 Hz
[ ] You can explain what aliasing is and why it cannot be undone
[ ] You know that MNE stores volts and papers use microvolts
[ ] You can build Info, attach a montage, and wrap an array
[ ] raw_eeg_plot.py prints the summary shown above and saves two figures
[ ] exercises.py prints 9/9 PASS
```

## Part 9: Exercises

The folder contains `exercises.py` with four exercises and nine checks:

```bash
python exercises.py
```

1. **Hemisphere classifier.** Write `classify_hemisphere(ch_name)` returning
   `"left"`, `"right"`, or `"midline"`. `Cz` is midline, odd numbers are left,
   even numbers are right, and `Fp1` must work as well as `C3`.
2. **Nyquist.** Write `nyquist_frequency(sfreq)` and
   `is_aliasing_safe(signal_freq, sfreq)`. At 250 Hz the limit is 125 Hz; a 60 Hz
   signal sampled at 100 Hz is not safe.
3. **Info and montage.** Build an `Info` object for six channels at 250 Hz and
   attach `standard_1020`. The checker verifies the names, the rate, and that a
   montage is present.
4. **RawArray in volts.** Convert a `(6, 1000)` microvolt array and wrap it. The
   checker verifies the shape and that the peak is between 10 and 200 microvolts,
   which catches the forgotten `1e-6`.

Two more with no automatic check:

- Change `sfreq` to 100 Hz and keep the 60 Hz rhythm in the synthetic signal. Plot
   the result and describe what the rhythm became. Then resample properly with
  `raw.resample(100)` from a 250 Hz version and compare.
- Print `raw.info` and find the channel types, the sampling rate, and the montage
  name. Then remove the montage and run `raw.plot_sensors(show=False)` to see the
  error MNE raises.

## Part 10: What comes next

L3.2 takes this trace apart by frequency. You will see the bands that BCI papers
name, why the 8 to 13 Hz mu rhythm over the motor cortex is the workhorse of motor
imagery, and how to compute band power with a periodogram instead of guessing from
the raw line.
