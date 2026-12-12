# Phase 3 - EEG Signal Processing

*7 lectures plus one project. The phase that turns a recording into a table.*

This phase takes a raw EEG recording to clean, band-limited, epoched arrays that a
decoder can use. It is the signal-processing half of the course, and it is where
most beginner pipelines quietly break: units converted wrong, filters applied in
the wrong direction, artifacts larger than the signal, and windows shuffled across
time.

Every lecture ends with a script whose printed output you can compare against the
notes, and an `exercises.py` that prints PASS or FAIL per check and keeps going
after a failure.

New here? Read [What is a BCI](../docs/what-is-bci.md) first, then
[Phase 1](../phase-01-numpy-scientific/README.md) if NumPy is new to you.

## Before you start

- Python 3.12 or newer, with the dependencies from
  [`requirements.txt`](../requirements.txt) installed in a virtual environment.
- Phase 1, so that array shapes and slicing are routine.
- Phase 2 helps for the leakage lectures. L3.4 and the project use the same
  fit-on-train-only rule that L2.2 introduced.

```bash
python -m pip install -r requirements.txt
```

MNE is the library this phase is built on. Every lecture creates its own synthetic
data, so there is no download and no dataset to place anywhere. The project can
also run on a real recording, and the README says how.

## Lectures

| ID | Lecture | Topics | Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| L3.1 | [Brain signals and EEG basics](lecture-01-brain-signals-and-eeg-basics/notes.md) | Where the voltage comes from, microvolts, the 10-20 system, sampling rate and Nyquist, montages, MNE `Info` and `RawArray` | `raw_eeg_plot.py` and 9 checks | Published |
| L3.2 | [Frequency bands and the sensorimotor rhythm](lecture-02-frequency-bands-and-smr/notes.md) | Delta through gamma, the mu rhythm, ERD and ERS, the contralateral rule, Welch band power, P300 and SSVEP | `erd_topomap.py` and 8 checks | Published |
| L3.3 | [Digital filtering](lecture-03-digital-filtering/notes.md) | FIR versus IIR, the 4 to 40 Hz band-pass, 50 and 60 Hz notch, zero-phase filtering, edge effects | `filter_before_after.py` and 11 checks | Published |
| L3.4 | [Artifacts, ICA and temporal leakage](lecture-04-artifacts-ica-and-temporal-leakage/notes.md) | EOG, EMG and ECG patterns, ICA as unmixing, train-only ICA, the `filtfilt` boundary leak | `ica_and_edge_demo.py` and 10 checks | Published |
| L3.5 | [Epoching and the MNE workflow](lecture-05-epoching-and-mne-workflow/notes.md) | Events and event codes, `mne.Epochs`, baseline correction, peak-to-peak rejection, ERP averaging | `epochs_and_erp.py` and 10 checks | Published |
| L3.6 | [EEG feature extraction](lecture-06-eeg-feature-extraction/notes.md) | Band power, Hjorth parameters, Morlet wavelets, one covariance matrix per trial, CSP preview | `covariance_heatmaps.py` and 8 checks | Published |
| L3.7 | [Covariance in depth](lecture-07-covariance-in-depth/notes.md) | Symmetry, PSD versus SPD, the singularity fix with Ledoit-Wolf shrinkage, Riemannian geometry intro | 9 checks that end with a shrinkage covariance function | Published |

Every folder has notes, runnable code where the lecture needs it, and an
`exercises.py` with a PASS or FAIL checker.

## Project: EEG Preprocessing Pipeline

One reusable module that takes a raw recording through a 4 to 40 Hz band-pass, a
50 Hz notch, train-only ICA, epoching with baseline and rejection, and a Ledoit-Wolf
covariance estimate, plus a notebook that runs it end to end.

```bash
cd project-eeg-preprocessing-pipeline
python check_project.py
```

Start with the [project README](project-eeg-preprocessing-pipeline/README.md). The
checker grades fifteen criteria, including the train-only ICA fit, the frozen apply
to the held-out split, baseline correction, rejection and strict positive
definiteness of every covariance matrix. It builds its own synthetic recording, so
no download is needed to be graded.

## How each lecture is organised

1. What the lecture is, why it comes at this point, what you can do afterwards, and
   where it leads. Read this first, it is four short paragraphs.
2. Parts with explanations and small code examples.
3. A lecture output: one script that you build, run, and compare against the
   printed output in the notes.
4. Mistakes to expect, a checkpoint list, and the exercises.

## Order of work

Do them in order. L3.3 assumes the bands from L3.2, L3.4 measures the boundary leak
that L3.3 creates, and L3.5 epochs the cleaned recording. L3.6 and L3.7 build the
covariance matrices that Phase 4 classifies.

| If you have | Do this |
| :--- | :--- |
| 1 hour | L3.1, no code needed |
| 4 hours | L3.1 to L3.3, including exercises |
| A weekend | L3.1 to L3.5 |
| A week | Everything plus the project |

## The four traps this phase is built around

**Units.** MNE stores volts, papers talk in microvolts, and a forgotten `1e-6`
changes nothing you can see on a plot while making every number you report wrong by
six orders of magnitude. L3.1 makes the conversion explicit twice.

**Power is squared amplitude.** Halving the amplitude of a rhythm cuts its power to
a quarter, which is an ERD of about minus 75 percent, not minus 50. L3.2 measures
this on a real periodogram instead of asserting it.

**Filtering before the split.** A zero-phase filter reads samples on both sides of
every output point, so filtering a whole recording and then splitting it moves test
energy into the training half. L3.4 measures the size of the leak.

**Fitting a preprocessing step on test data.** ICA learns a spatial unmixing matrix
from the data it sees. Fit it on train plus test and the test trials have already
shaped the model that scores them. L3.4 and the project both check this.

## Running the code

Each lecture folder is self-contained. From inside a lecture folder:

```bash
python raw_eeg_plot.py         # L3.1, writes two figures
python erd_topomap.py          # L3.2, writes one figure
python filter_before_after.py  # L3.3, writes one figure
python ica_and_edge_demo.py    # L3.4, writes one figure
python epochs_and_erp.py       # L3.5, writes one figure
python covariance_heatmaps.py  # L3.6, writes one figure
python exercises.py            # any lecture, prints its checks
```

L3.7 is exercises only, because the covariance functions it builds are used
directly by the project.

Each output script saves its figure next to itself, and `.gitignore` keeps those
images out of the repository.

## What you can do when this phase is done

- Explain what EEG measures, and why it is a sum of synchronised activity rather
  than single spikes.
- Read any 10-20 channel name and say which lobe and hemisphere it covers.
- Convert between microvolts and volts without hesitating, and compute the Nyquist
  frequency for a given sampling rate.
- Name the five frequency bands and compute band power with a Welch periodogram.
- Filter a recording with a band-pass and a notch, and explain zero phase and its
  edge cost.
- Remove a blink with ICA fitted on the training split only, and prove the
  component was chosen without the test half.
- Build events, cut epochs, correct a baseline, reject bad trials, and average an
  ERP.
- Compute one covariance matrix per trial and make it strictly positive definite
  with Ledoit-Wolf shrinkage.

## After this phase

Phase 4 turns the covariance matrices from L3.6 and L3.7 into features and decodes
them: CSP on the band-passed epochs, tangent-space mapping on the SPD matrices, and
a subject-wise benchmark. Every number in that phase assumes the chain here is
leak-free, so this is the last chance to get the split right before the protocol
gets harder.
