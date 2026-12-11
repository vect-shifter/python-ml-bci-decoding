# Phase 3 - EEG Signal Processing

*7 lectures planned, 2 published so far. This phase is being written.*

This phase turns a raw EEG recording into the clean, band-limited, epoched arrays
that a decoder can use. It is the signal-processing half of the course, and it is
where most beginner pipelines quietly break: units converted wrong, filters applied
in the wrong direction, artifacts larger than the signal, and windows shuffled
across time.

Two lectures are live. The rest are in progress and will appear here as they are
finished, in order.

## What is published

| ID | Lecture | Topics | Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| L3.1 | [Brain signals and EEG basics](lecture-01-brain-signals-and-eeg-basics/notes.md) | Where the voltage comes from, microvolts, the 10-20 system, sampling rate and Nyquist, montages, MNE `Info` and `RawArray` | `raw_eeg_plot.py` and 9 checks | Published |
| L3.2 | [Frequency bands and the sensorimotor rhythm](lecture-02-frequency-bands-and-smr/notes.md) | Delta through gamma, the mu rhythm, ERD and ERS, the contralateral rule, Welch band power, P300 and SSVEP | `erd_topomap.py` and 8 checks | Published |

## What is still to come

| ID | Lecture | Topics | Planned output |
| :--- | :--- | :--- | :--- |
| L3.3 | Digital filtering | FIR versus IIR, the 4 to 40 Hz band-pass, 50 and 60 Hz notch, zero-phase filtering, edge effects | Before and after spectra |
| L3.4 | Artifacts, ICA and temporal leakage | Eye, muscle and heart artifacts, train-only ICA, filter edge effects measured | ICA components and an edge-effect demo |
| L3.5 | Epoching and the MNE workflow | Events, `mne.Epochs`, baseline correction, rejection, event-related potentials | Clean epochs and ERP plots |
| L3.6 | EEG feature extraction | Band power, covariance matrices, Hjorth parameters, wavelets, a CSP preview | Covariance heatmaps |
| L3.7 | Covariance in depth | Symmetry, positive semi-definiteness, Ledoit-Wolf shrinkage, whitening | The Phase 3 project |

**Project (not yet published): EEG Preprocessing Pipeline.** One reusable module
that takes a raw recording through a 4 to 40 Hz band-pass, a 50 Hz notch,
train-only ICA, epoching, and a shrinkage covariance estimate.

## Before you start

- Python 3.12 or newer, with the dependencies from
  [`requirements.txt`](../requirements.txt) installed in a virtual environment.
- Phase 0, so that installing a package and reading a traceback are routine.
- Phase 2 is helpful but not required. Almost no machine learning happens in these
  two lectures.

```bash
python -m pip install -r requirements.txt
```

MNE is the library this phase is built on. The first lecture installs nothing
extra beyond `requirements.txt`, and it creates its own synthetic data, so there is
no download and no dataset to place anywhere.

## How each lecture is organised

1. What the lecture is, why it comes at this point, what you can do afterwards, and
   where it leads. Read this first, it is four short paragraphs.
2. Parts with explanations and small code examples.
3. A lecture output: one script that you build, run, and compare against the
   printed output in the notes.
4. Mistakes to expect, a checkpoint list, and the exercises.

Every exercise file prints PASS or FAIL per check and keeps going after a failure,
so one run shows everything that still needs work.

## The two traps this phase is built around

**Units.** MNE stores volts, papers talk in microvolts, and a forgotten `1e-6`
changes nothing you can see on a plot while making every number you report wrong by
six orders of magnitude. L3.1 makes the conversion explicit twice.

**Power is squared amplitude.** Halving the amplitude of a rhythm cuts its power to
a quarter, which is an ERD of about minus 75 percent, not minus 50. L3.2 measures
this on a real periodogram instead of asserting it.

Later lectures add the two remaining traps: filtering a whole recording before
splitting it, and fitting ICA on all the data including the part you will test on.

## Running the code

Each lecture folder is self-contained. From inside a lecture folder:

```bash
python raw_eeg_plot.py     # L3.1, writes two figures
python exercises.py        # L3.1, prints 9 checks
```

```bash
python erd_topomap.py      # L3.2, writes one figure
python exercises.py        # L3.2, prints 8 checks
```

Both output scripts save their figures next to themselves, and `.gitignore` keeps
those images out of the repository.

## What you can do after the published lectures

- Explain what EEG measures, and why it is a sum of synchronised activity rather
  than single spikes.
- Read any 10-20 channel name and say which lobe and hemisphere it covers.
- Convert between microvolts and volts without hesitating, and compute the Nyquist
  frequency for a given sampling rate.
- Build an MNE `Info` object, attach a montage, and wrap an array in `RawArray`.
- Name the five frequency bands and say what each one usually reflects.
- Compute band power with a Welch periodogram and report an ERD or ERS as a
  percentage.
- Apply the contralateral rule and predict which electrode drops for an imagined
  hand movement.

## After this phase

Phase 4 uses the channel positions and the band-power idea from these lectures to
build spatial filters. The covariance matrices from L3.7 become the features that
the Phase 4 classifiers consume, and the cross-subject splits from Phase 2 come
back as the main evaluation question.
