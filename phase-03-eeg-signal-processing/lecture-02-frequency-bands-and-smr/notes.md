# L3.2: Frequency Bands and the Sensorimotor Rhythm

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.2` | ~3 hours (1.5 hours reading, 1.5 hours hands-on)

**Topics:** delta, theta, alpha, beta and gamma bands, the mu rhythm, ERD and ERS, the contralateral rule, P300, SSVEP
**Expected output:** `erd_topomap.py` printing mu power per channel and saving a scalp map of the drop, and eight solved checks in `exercises.py`
**Requires:** [L3.1 Brain signals and EEG basics](../lecture-01-brain-signals-and-eeg-basics/notes.md). You need sampling rate, channel names, and MNE `Info` with a montage.
**Next:** more of Phase 3 is on the way: artifacts, filtering, epoching, and cross-subject leakage.

## What this lecture is

The same EEG trace, read by frequency. A raw recording is a mix of rhythms at
different speeds, and the useful ones for BCI are a narrow set. This lecture names
the five bands, explains the two rhythms over the motor cortex, shows how to
measure a power change during imagined movement, and covers the other two BCI
paradigms. The output builds a nine-channel recording where the mu rhythm drops at
one electrode, then draws that drop on a head map.

## Why we do it now

Motor imagery is the running example of this course, and it is a frequency effect.
When you imagine moving your right hand, the rhythm around 10 Hz over the left
motor cortex loses power. That drop, not a spike or a slow wave, is what Phase 4
classifies.

The second reason is that frequency is how EEG papers talk. "Mu ERD over C3 at
10 Hz" is a complete description of an experiment to someone in the field. Without
the bands and the two acronyms, every abstract is unreadable.

## What you can do after this lecture

- Name the five classic bands with their frequency ranges and typical behaviour.
- Explain what the mu rhythm is and where it lives on the scalp.
- Define ERD and ERS in words and in one formula.
- Apply the contralateral rule to predict which electrode drops for a hand.
- Compute band power with a Welch periodogram and integrate a band correctly.
- Explain why halving the amplitude cuts power to a quarter.
- Describe P300 and SSVEP and say which region each one uses.

## Where it leads

L3.3 and L3.4 filter these bands properly, which matters because band power is only
as good as the filter that isolates it. Phase 4 builds spatial filters that turn
"power at C3" into "power from the left motor cortex" and classifies the result.
Phase 5 learns its own frequency features from the raw signal.

---

## Part 1: The five bands

EEG is a mixture. A Fourier transform or a periodogram splits it into frequencies,
and the field has names for the ranges:

| Band | Range | Where it is strongest | What it usually reflects |
| :--- | :--- | :--- | :--- |
| Delta | 0.5 to 4 Hz | widespread, frontal | deep sleep, slow drifts, some eye movement |
| Theta | 4 to 8 Hz | frontal midline, `Fz` | drowsiness, memory load, cognitive effort |
| Alpha | 8 to 12 Hz | occipital, `O1`, `Oz`, `O2` | relaxed wakefulness, eyes closed |
| Beta | 13 to 30 Hz | central, `C3`, `Cz`, `C4` | active thinking, motor planning, rebound |
| Gamma | above 30 Hz | widespread | perception, and on the scalp mostly muscle noise |

Two notes on the table.

The edges are conventions, not physics. Some papers put alpha at 8 to 13 Hz, some
put the delta cut-off at 0.1 Hz. When you compare results, check the bands each
paper used, because a 0.5 Hz difference at the edge changes the numbers.

The ranges are not equally useful. Below about 4 Hz you mostly get drift, sweat,
and eye movements. Above about 40 Hz on the scalp you mostly get muscle activity
and line noise. That is why almost every motor imagery pipeline band-passes to
roughly **4 to 40 Hz** or **8 to 30 Hz** before doing anything else. You are not
throwing away the brain, you are throwing away the parts of the spectrum where the
brain is buried.

### Alpha is the easiest one to see

Close your eyes for a few seconds. Alpha over the occipital electrodes grows. Open
them, and it shrinks. This is the alpha blocking response, it is large, and it is
why alpha is the first rhythm anyone demonstrates.

For BCI, alpha is useful for a simple two-state switch and for detecting
relaxation, but the interesting rhythms for control are over the motor cortex.

## Part 2: The sensorimotor rhythm and mu

Over the central electrodes, `C3`, `Cz`, and `C4`, there is a rhythm at 8 to 12 Hz
called the **mu rhythm**. It is part of the broader **sensorimotor rhythm**, or
SMR, which also includes central beta around 13 to 30 Hz.

The mechanism in one paragraph. When your hand is at rest, the motor cortex neurons
that control it idle in a synchronised rhythm, and that synchrony produces a clear
mu oscillation at the scalp. When you move the hand, or even imagine moving it,
those neurons desynchronise to do the work. Synchrony drops, the oscillation
weakens, and the measured power at that electrode falls. The system goes from
"idle and humming" to "busy and noisy".

That power drop is the signal a motor imagery BCI reads.

### Mu versus occipital alpha

Both sit near 10 Hz. They differ in location and in what modulates them:

| | Mu | Occipital alpha |
| :--- | :--- | :--- |
| Location | `C3`, `Cz`, `C4` | `O1`, `Oz`, `O2` |
| Modulated by | movement, imagined movement | eyes open or closed, visual attention |
| Used for | motor imagery BCI | relaxation, visual paradigms |

On a scalp map they appear in different places, which is why the montage from L3.1
matters.

## Part 3: ERD and ERS

To report a change in power, you need a baseline. The convention is the resting
period of the same trial or the same session:

```text
ERD / ERS percent = ((P_task - P_rest) / P_rest) * 100
```

| Result | Name | Meaning |
| :--- | :--- | :--- |
| negative | ERD, event-related desynchronization | power dropped during the task |
| zero | no change | the feature carries no information |
| positive | ERS, event-related synchronization | power rose during the task |

Beta rebound after a movement is the classic ERS: power in the beta band rises
above baseline when you stop moving. Mu ERD during movement is the classic ERD.

### The contralateral rule

The brain controls the opposite side of the body. This simple fact organises the
whole motor imagery literature:

| Imagined movement | Hemisphere at work | Electrode with the drop |
| :--- | :--- | :--- |
| right hand | left motor cortex | `C3` |
| left hand | right motor cortex | `C4` |
| both feet | midline | `Cz` |

So a right-hand imagined movement produces a **negative** ERD at `C3`, and a small
positive ERS at `C4` is common too, because the idle hemisphere rebounds. That
opposite-sign pattern is what makes two-class motor imagery decodable: the
difference between `C3` and `C4` power is one number per trial.

### Why power is squared amplitude

This surprises people and it matters for every number you report.

A sine wave of amplitude `A` has power proportional to `A squared`. Halve the
amplitude and the power falls to one quarter, which is an ERD of minus 75 percent,
not minus 50. Measured in the exercises:

```text
amplitude 20 -> power 199.0
amplitude 10 -> power 52.5
ERD = -73.6 percent
```

The small gap from exactly minus 75 is spectral leakage in the periodogram, and it
is normal. So when a paper reports 40 percent ERD, that is a power change of 40
percent, which corresponds to a much smaller change in the raw waveform. Do not
confuse the two.

## Part 4: P300 and SSVEP

Motor imagery is one of three paradigms this course benchmarks in Phase 4. The
other two use different mechanisms, and both are worth recognising.

### P300, in the time domain

A P300 is a positive voltage deflection about **300 milliseconds** after a rare,
attended stimulus. The standard design is the oddball task: frequent stimuli, one
rare target, and the subject counts the targets. The rare one produces a large
positive wave over the parietal midline, strongest around `Pz` and `Cz`.

For BCI it is the basis of the P300 speller. Rows and columns of a letter grid
flash in sequence, the subject attends to one letter, and the flashes that contain
that letter produce a P300. Decoding means finding those few flashes among many,
which is exactly the imbalance problem from L2.5.

P300 does not use frequency bands. You average many trials time-locked to the
stimulus and look at the waveform, which is called an event-related potential.

### SSVEP, in the frequency domain

If a subject stares at something flickering at 12 Hz, the visual cortex oscillates
at 12 Hz too, plus harmonics at 24 and 36 Hz. That is a steady-state visual evoked
potential. The response is strongest over `O1`, `Oz`, and `O2`.

A four-target SSVEP speller flickers four boxes at four different frequencies and
decides which one the subject is looking at by finding the strongest peak in the
occipital spectrum. It usually gives the highest accuracy of the three paradigms,
at the cost of requiring the user to keep their eyes on a flickering target.

| Paradigm | Signal | Region | Typical accuracy | Main drawback |
| :--- | :--- | :--- | :--- | :--- |
| Motor imagery | mu and beta power change | `C3`, `Cz`, `C4` | moderate | needs training, varies by subject |
| P300 | positive wave at 300 ms | `Pz`, `Cz` | high with averaging | slow, one decision per several flashes |
| SSVEP | oscillation at the flicker frequency | `O1`, `Oz`, `O2` | highest | visual fatigue, needs gaze |

## Part 5: Lecture output, the ERD scalp map

The script simulates two four-second recordings over nine channels. In the resting
one, all sensorimotor channels carry a strong 10 Hz rhythm. In the imagined
movement one, the amplitude at `C3` drops from 20 to 10 microvolts, with a small
spread to `F3` and `P3`. Then it measures the mu band power in both and draws the
percentage change on a head map.

Create `erd_topomap.py`:

```python
"""Mu-band ERD for simulated right-hand motor imagery."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import welch

mne.set_log_level("ERROR")

ch_names = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4"]
sfreq = 250.0
n_times = int(4.0 * sfreq)
times = np.arange(n_times) / sfreq
rng = np.random.default_rng(42)


def make_eeg(mu_amps):
    """Nine channels, each a 10 Hz rhythm at the given amplitude plus noise."""
    data = np.zeros((len(ch_names), n_times))
    for index, amplitude in enumerate(mu_amps):
        phase = rng.uniform(0, 2 * np.pi)
        mu = amplitude * np.sin(2 * np.pi * 10.0 * times + phase)
        noise = rng.normal(0.0, 4.0, size=n_times)
        data[index] = mu + noise
    return data


def band_power(signal, fs, fmin=8.0, fmax=12.0):
    """Integrated power between fmin and fmax, from a Welch periodogram."""
    freqs, psd = welch(signal, fs=fs, nperseg=int(fs * 2))
    mask = (freqs >= fmin) & (freqs <= fmax)
    return float(np.trapezoid(psd[mask], freqs[mask]))
```

Then the two conditions and the loop, and finally the topomap:

```python
rest_amps = [10, 10, 10, 20, 18, 20, 12, 12, 12]
task_amps = [8, 10, 10, 10, 17, 20, 10, 12, 12]

rest_eeg = make_eeg(rest_amps)
task_eeg = make_eeg(task_amps)

erd_pct = np.zeros(len(ch_names))
for index in range(len(ch_names)):
    p_rest = band_power(rest_eeg[index], sfreq)
    p_task = band_power(task_eeg[index], sfreq)
    erd_pct[index] = ((p_task - p_rest) / p_rest) * 100.0

info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))

fig, ax = plt.subplots(figsize=(5, 4.5))
image, _ = mne.viz.plot_topomap(
    erd_pct, info, axes=ax, show=False, vlim=(-80, 20), cmap="RdBu_r"
)
colorbar = plt.colorbar(image, ax=ax, shrink=0.8)
colorbar.set_label("Mu band ERD / ERS (%)")
```

Run it:

```bash
python erd_topomap.py
```

```text
Mu band power, 8 to 12 Hz, rest versus right-hand imagery
channel |     rest |     task |   ERD %
--------------------------------------
     F3 |     45.1 |     33.0 |   -26.8
     Fz |     51.3 |     51.5 |    +0.4
     F4 |     50.9 |     49.4 |    -3.0
     C3 |    199.0 |     52.5 |   -73.6
     Cz |    159.7 |    145.2 |    -9.0
     C4 |    198.5 |    199.9 |    +0.7
     P3 |     75.0 |     47.8 |   -36.2
     Pz |     71.7 |     71.3 |    -0.5
     P4 |     71.5 |     74.5 |    +4.2

Strongest drop: C3 at -73.6 percent
Contralateral side of a right-hand movement: C3 (left hemisphere)
Saved erd_topomap.png
```

### Reading the output

`C3` drops by 73.6 percent, close to the minus 75 that halving the amplitude
predicts. `C4` stays flat at plus 0.7. That pair is the whole experiment: one
electrode drops, its opposite does not, and the difference between them separates
right-hand imagery from rest.

The smaller drops at `F3` and `P3` come from the amplitudes in `task_amps`, 10
against 12, and they mimic the way a real source spreads across neighbouring
electrodes through volume conduction. `Cz` drops 9 percent because its amplitude
went from 18 to 17, which is a real but small change.

Notice also that the noise does not average to exactly zero in four seconds. `P4`
rises 4.2 percent with no amplitude change at all. That is why you never trust a
single trial, and why every BCI paper averages over many trials and reports a
spread.

The figure is a topographic map seen from above, nose at the top. Blue is a power
drop, concentrated at the left central electrode. Once you have seen this picture,
you can read the same figure in a paper without stopping.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| ERD of minus 90 percent everywhere | Baseline is near zero, so the ratio explodes | Use a real resting baseline with visible power |
| ERD flips sign between runs | Too few trials, noise dominates | Average more trials, report the spread |
| Band power depends on trial length | Periodogram resolution changes with length | Fix the window length, use `nperseg` |
| Mu band power includes alpha | Electrodes or bands overlap | Check the montage, look at the scalp map |
| Everything above 30 Hz is loud | Muscle artifact | Band-pass to 40 Hz before analysis |
| `np.trapz` deprecation warning | The function was renamed | Use `np.trapezoid` |
| P300 never appears | Stimuli not time-locked, or no rare condition | Check the event markers and the design |

## Part 7: Checkpoint

```text
[ ] You can list the five bands with ranges
[ ] You can say where mu lives and what makes it drop
[ ] You can define ERD and ERS with a formula
[ ] You can apply the contralateral rule to right hand, left hand and feet
[ ] You know that halving amplitude is minus 75 percent power
[ ] You can compute band power from a Welch periodogram
[ ] You can describe P300 and SSVEP in one sentence each
[ ] erd_topomap.py prints the table shown above and saves the map
[ ] exercises.py prints 8/8 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and eight checks:

```bash
python exercises.py
```

1. **Band classifier.** Write `classify_band(freq_hz)` for the five ranges,
   including the edges: 4 Hz is theta, 12 Hz is alpha, 40 Hz is gamma.
2. **Contralateral rule.** Write `expected_erd_channel(imagined_hand)` returning
   `C3` for the right hand, `C4` for the left, `Cz` for the feet.
3. **Welch band power.** Write `compute_band_power(...)` using `welch` and
   `np.trapezoid`. A pure 10 Hz signal must give strong mu power and almost no
   beta power.
4. **ERD percent.** Write `compute_erd_percent(rest, task)`. Halving the amplitude
   must give about minus 75, and doubling the power must give exactly 100.

Two more with no automatic check:

- Change `task_amps` so that the drop is at `C4` instead of `C3`, then rerun. The
  map should mirror. Explain what imagined movement would produce that pattern.
- Compute the beta band power, 13 to 30 Hz, for the same two conditions. The
  synthetic signal has no beta at all, so both numbers should be near zero. That
  is a useful check: a band with no signal should give no result, not a small
  random one you then over-interpret.

## Part 9: What comes next

The rest of Phase 3 is being written. Next up are artifacts, where blinks and
muscle activity are several times larger than the signal you want, and then
filtering, where the choice of filter changes the band power you just learned to
measure. After that come epoching and the cross-subject leakage that Phase 4
depends on.
