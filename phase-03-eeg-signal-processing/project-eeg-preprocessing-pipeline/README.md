# Phase 3 Project: EEG Preprocessing Pipeline

**Phase 3: EEG Signal Processing** | Capstone for Phase 3 | ~5 to 7 hours

## What this project is

One importable module, `eeg_pipeline.py`, that takes raw EEG from a train and
test split all the way to Ledoit-Wolf covariance matrices, plus a notebook that
runs it end to end and shows you what each stage did. Every stage is one
function, every function returns something you can inspect, and the whole chain
has to survive the test Phase 2 taught: nothing from the test split may touch a
number the train split was built from.

The chain is short. The order is the whole project:

```text
Raw EEG (train & test split first!)
  -> 4-40 Hz Band-Pass Filter (per split, no boundary leakage)
  -> 50 Hz Notch Filter
  -> Train-Only ICA (fit on raw_train, apply frozen ICA to raw_train & raw_test)
  -> Epoching + Baseline Correction + Peak-to-Peak Rejection
  -> Ledoit-Wolf Shrinkage Covariance Matrices (verified strictly SPD)
```

This is the gate for Phase 3. Phase 4 computes CSP and Riemannian geometry on
exactly these covariance matrices, so a chain with a leak, a misaligned label,
or a covariance that is not positive definite stops you there.

## Why it matters

Every lecture in Phase 3 taught one stage. L3.3 taught the band-pass and the
notch and the rule that MNE filters in place. L3.4 taught train-only ICA and
measured the boundary leak that `filtfilt` causes across a split. L3.5 taught
events, baseline correction and rejection. L3.6 taught the shape
`(trials, channels, time)` and covariance features. L3.7 taught why a sample
covariance from a short trial is not good enough and what shrinkage does.

The project is where the pieces have to fit in the right order. Filtering comes
before epoching and before ICA. The split comes before all of it. If any stage
is in the wrong place, the checker says which one.

## What you produce

```text
project-eeg-preprocessing-pipeline/
|-- README.md                 this file
|-- eeg_pipeline.py           your reusable module, with TODOs to complete
|-- demo_pipeline.ipynb       your end-to-end walkthrough (you write this)
|-- check_project.py          grades your work
|-- figures/                  before/after PSD and covariance plots
```

`eeg_pipeline.py` and `check_project.py` ship with the project. You write the
module bodies and the notebook. `figures/` is created by your notebook.

## Dataset

Demonstrate the module on either of these:

1. A real public Motor Imagery recording, for example through MNE or MOABB.
   A real recording is allowed, but its first load downloads data, so record
   the dataset name and the session you used in the notebook.
2. A realistic synthetic two-session recording, which needs no download:
   slow drift around 1 Hz, 50 Hz mains hum, frontal eye blinks, and two
   deliberately corrupted artifact trials.

The synthetic option is the default because it is deterministic, CPU-only, and
small enough that the notebook runs in a minute. Build it with numpy and
`mne.io.RawArray`, seed the random generator, and split the two sessions before
any filter touches a sample.

`check_project.py` never uses your data. It builds its own small synthetic
recording, so you can be graded with no downloads at all.

## Requirements

### 1. The reusable module

Keep these names and signatures. The grader imports the module and calls them,
so a rename is a failure even if the code is right. Everything is in volts,
because that is what MNE stores: a 20 microvolt rhythm is `20e-6`.

- `filter_raw(raw, l_freq=4.0, h_freq=40.0, notch_freq=50.0)`
- `fit_train_ica(raw_train, n_components=None, exclude_indices=None)`
- `apply_ica(ica, raw)`
- `epoch_and_reject(raw, events, event_id, tmin, tmax, baseline, reject_uv)`
- `compute_shrinkage_covariances(X)`
- `build_pipeline(...)`, taking the two splits, their events and `event_id`,
  plus the keyword arguments listed under the stage functions below.

**`filter_raw`** returns a new `Raw` with the 4 to 40 Hz band-pass and the
50 Hz notch applied. It must work on a copy and leave the input untouched:
MNE filters in place, so forgetting the copy silently changes data that every
later step reads. Pass `notch_freq=None` to skip the notch; the grader uses
that to test the notch on its own, because the 40 Hz high cut would otherwise
hide what the notch did.

**`fit_train_ica`** fits `mne.preprocessing.ICA` on `raw_train` only and
returns it with `ica.exclude` set to `exclude_indices` (an empty list when the
argument is `None`). Fix `random_state` so two runs agree. Nothing about the
test recording may inform this fit, not the number of channels, not the rank,
not a single sample.

**`apply_ica`** returns a copy of `raw` with the frozen ICA applied. It must
not fit anything: the unmixing matrix was learned on the training split, and
the same matrix is reused for the held-out split. Applying it twice must give
the same output twice.

**`epoch_and_reject`** returns three things: the clean `mne.Epochs`, a 3D array
`X` of shape `(n_trials, n_channels, n_times)` in volts, and integer labels
`y` aligned row for row with the kept epochs. Use baseline correction and a
peak-to-peak rejection, and take the reject threshold in microvolts:
`reject_uv` is a number like `150`, while MNE's `reject` dictionary wants
volts, so convert once. `y` may be the event codes or a consistent remap of
them; what matters is that kept trial `i` gets the label of the event that
produced row `i`.

**`compute_shrinkage_covariances`** returns one `(n_channels, n_channels)`
Ledoit-Wolf covariance per trial, shape `(n_trials, n_channels, n_channels)`,
in the same units as `X`. Do not normalise or rescale; the trace of the
estimate should stay close to the trace of the sample covariance. Include an
assertion or check that every output matrix is strictly SPD:
`min(np.linalg.eigvalsh(C)) > 0`. A covariance matrix that is only positive
semi-definite is not usable in Phase 4.

If `pyriemann` is installed you may use
`pyriemann.estimation.Covariances(estimator="lwf")`. If it is not, implement
the Ledoit-Wolf estimate with numpy: the sample covariance `S`, the shrinkage
target `mu * I` with `mu = trace(S) / n_channels`, and the Ledoit-Wolf
shrinkage intensity `alpha` in `(0, 1)` give
`C = (1 - alpha) * S + alpha * mu * I`. `sklearn.covariance.LedoitWolf` does
the same thing. The grader checks behaviour, not the library.

**`build_pipeline`** runs the whole chain and returns a dictionary with at
least these keys:

| Key | Value |
| :--- | :--- |
| `raw_train_filtered` | train split after band-pass and notch |
| `raw_test_filtered` | test split after band-pass and notch |
| `ica` | ICA fitted on the filtered training split only |
| `raw_test_clean` | test split after the frozen ICA |
| `epochs_test` | clean test epochs after baseline and rejection |
| `X_test` | `(n_trials, n_channels, n_times)` test data |
| `y_test` | labels for the kept test epochs |
| `cov_test` | `(n_trials, n_channels, n_channels)` covariances |

Returning the matching train keys (`raw_train_clean`, `epochs_train`,
`X_train`, `y_train`, `cov_train`) is recommended, because a classifier needs
the training features, but only the keys above are graded. `build_pipeline`
must accept the same `tmin`, `tmax`, `baseline`, `reject_uv`, `n_components`
and `exclude_indices` arguments as the stage functions, and it must not keep
state between calls: two runs on the same input give the same numbers.

### 2. The demo notebook

`demo_pipeline.ipynb` must run top to bottom with zero errors and display:

1. **Before versus after PSD.** One plot with the raw and cleaned spectra of
   the same channel. The 1 Hz drift and the 50 Hz hum should be suppressed
   while the 8 to 30 Hz sensorimotor rhythm is preserved. Report the measured
   power at 1, 10 and 50 Hz, like L3.3 did.
2. **Train-only ICA diagnostic.** The blink correlation before and after
   applying the frozen ICA on the unseen test split. A fit on the whole
   recording would make this number look good for the wrong reason; fit on
   train, apply to test, and say so in one sentence.
3. **Epoch retention summary.** How many events you gave the pipeline, how
   many epochs survived peak-to-peak rejection, and which trials were dropped.
4. **Covariance quality audit.** Minimum eigenvalue and condition number of
   the raw sample covariance versus the Ledoit-Wolf covariance, plus
   class-averaged covariance heatmaps. Save the figures to `figures/`.

The notebook should reuse the module functions, not re-implement them. It is
the demonstration, the module is the deliverable.

### 3. The leakage rules

These are the reason the project exists, and each one is graded:

- Split the recording into train and test **before** filtering. `filtfilt` is
  zero-phase, so its backward pass carries energy from samples on the right
  into samples on the left. Filtering a continuous recording and then cutting
  it leaks across the boundary (L3.4 measured this).
- Fit ICA on the training split only. Do not concatenate train and test to
  give ICA "more data to work with".
- Apply the frozen ICA to the test split. Applying is a matrix multiply and
  learns nothing.
- Keep baseline correction, rejection and covariance estimation inside the
  split that produced the data. A mean computed over all trials is fitted
  state, and it belongs to train only.

## How to run

```bash
cd phase-03-eeg-signal-processing/project-eeg-preprocessing-pipeline
jupyter lab demo_pipeline.ipynb          # run it top to bottom
python check_project.py                  # grade the module
```

To prove the notebook runs cleanly without the browser:

```bash
jupyter nbconvert --to notebook --execute demo_pipeline.ipynb --inplace
```

`check_project.py` imports `eeg_pipeline.py`, builds a small synthetic
six-channel recording with numpy and MNE, and checks every stage. It does not
stop at the first failure, so one run shows everything left to do. It fits ICA
a few times, so expect about a minute on a laptop. No figure is written and
nothing is downloaded.

## Pass criteria

You pass when `python check_project.py` prints all fifteen criteria as PASS. In
detail:

1. The module exposes all six pipeline functions.
2. `filter_raw` returns a filtered copy and leaves the input Raw untouched.
3. The band-pass works: mean power in 52 to 60 Hz falls by more than 20 times.
4. The notch works: 50 Hz power with the notch is far below 50 Hz power without
   it, and `notch_freq=None` really skips the notch.
5. ICA is fitted on the training split only: `ica.n_samples_` fits inside the
   train recording, and both Raw objects are unchanged by the fit.
6. The frozen ICA is applied to the held-out test split: the blink correlation
   on test at least halves, the test Raw is not mutated, and applying twice
   gives the same result.
7. `epoch_and_reject` returns a real `mne.Epochs` whose shape agrees with `X`,
   the expected number of channels and the requested `tmin` to `tmax`, and the
   Raw it was given is unchanged.
8. Baseline correction is applied: the declared baseline is the one requested
   and every channel averages to zero over the baseline window.
9. Peak-to-peak rejection removes exactly the two corrupted trials and keeps
   the clean ones.
10. Labels are aligned with the kept epochs.
11. Every covariance matrix is symmetric.
12. Every covariance matrix is strictly positive definite: smallest
    eigenvalue above zero.
13. Ledoit-Wolf shrinkage is applied: on a short window, where the sample
    covariance is noisy, the off-diagonal entries are closer to zero than the
    raw covariance, and the trace is preserved.
14. The train and test splits are filtered separately; the filtered outputs
    match filtering each split on its own.
15. The module is importable and reusable: importing it writes no files,
    `build_pipeline` returns the required keys, two runs agree, and no Raw or
    Epochs object is hidden in a module-level global.

## Marking guide

If you are working through this alone, grade yourself with the same table the
checker uses:

| Level | What it looks like |
| :--- | :--- |
| Not yet | Filters a concatenated recording, or fits ICA on train plus test |
| Passing | All fifteen criteria, notebook runs clean, four required displays |
| Strong | A measured boundary-leak number, a covariance audit with real condition numbers, and a leakage check you designed yourself |

## Common ways this goes wrong

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `raw` changed after `filter_raw` | MNE filters in place | Start the body with `raw = raw.copy()` |
| Checker says the notch did nothing | `notch_freq=None` was ignored, so the notch cannot be tested alone | Skip the notch when the argument is `None` |
| Epochs are all rejected | Threshold in volts, not microvolts | Pass `reject={"eeg": reject_uv * 1e-6}` |
| Every blink correlation is already zero | Baseline correction on a window that contains the blink, or wrong channel | Keep the baseline short and in front of the event |
| Test blink correlation does not drop | ICA fitted with no exclusions, or fitted on test too | Set `ica.exclude` from train, then apply frozen |
| `ica.n_samples_` exceeds the train length | ICA was fitted on the concatenated recording | Fit on `raw_train` only |
| Covariance assertion fails | Raw sample covariance from too few samples, no shrinkage | Use Ledoit-Wolf, then assert `min_eig > 0` |
| Shrinkage check says off-diagonals did not shrink | Off-diagonals rescaled or the identity target is wrong | `C = (1 - alpha) * S + alpha * mu * I` |
| `y` does not line up with `epochs.events` | Labels rebuilt after dropping instead of taken from kept events | Use `epochs.events[:, 2]` |
| Two runs give different numbers | ICA started from a different random state | Pass `random_state=RANDOM_STATE` |
| `ConvergenceWarning: FastICA did not converge` | The checker's six-channel, 24 s recording is short for the fixed-point iteration | Harmless; raise `max_iter` in `fit_train_ica` if you want it quiet |
| `RuntimeWarning: filter_length is longer than the signal` | Filtering short epochs instead of the continuous recording | Filter the recording, then cut (L3.3) |

## Lectures this project depends on

The project is only solvable once Phase 3 is behind you. Each stage comes from
one lecture:

| Lecture | What this project uses from it |
| :--- | :--- |
| [L3.3 Digital filtering](../lecture-03-digital-filtering/notes.md) | The 4 to 40 Hz band-pass, the 50 Hz notch, copy before filtering, zero-phase edge effects |
| [L3.4 Artifacts, ICA and temporal leakage](../lecture-04-artifacts-ica-and-temporal-leakage/notes.md) | Blink components, fitting ICA on train only, the leak across a split boundary |
| [L3.5 Epoching and the MNE workflow](../lecture-05-epoching-and-mne-workflow/notes.md) | Events, `mne.Epochs`, baseline correction, peak-to-peak rejection |
| [L3.6 EEG feature extraction](../lecture-06-eeg-feature-extraction/notes.md) | The `(trials, channels, time)` shape, band power, covariance features |
| [L3.7 Covariance in depth](../lecture-07-covariance-in-depth/notes.md) | Symmetry, positive semi-definiteness, Ledoit-Wolf shrinkage, condition number |

If a lecture link is not live yet, it is still being written; the requirement
it feeds is stated in full above.

## What comes next

Phase 4 turns these covariance matrices into features and decodes them: CSP on
the band-passed epochs, tangent-space mapping on the SPD matrices, and a
subject-wise benchmark. Every number in that phase assumes the chain here is
leak-free, so this is the last chance to get the split right before the
protocol gets harder.

## Submission checklist

- [ ] Train and test recordings are split **before** filtering and ICA (zero
      temporal or spatial leakage).
- [ ] The 4 to 40 Hz band-pass and the 50 Hz notch are applied cleanly without
      mutating the original `Raw`.
- [ ] ICA is fitted strictly on training data and applied frozen to test data.
- [ ] Epochs use baseline correction and peak-to-peak rejection.
- [ ] All output `(C, C)` shrinkage covariance matrices pass the strict SPD
      check (`min_eig > 0`).
- [ ] `demo_pipeline.ipynb` runs top to bottom cleanly with zero errors.

## Files in this folder

- `eeg_pipeline.py` the reusable module you complete
- `demo_pipeline.ipynb` the notebook you write here
- `check_project.py` the grader, do not edit
- `figures/` written by your notebook
