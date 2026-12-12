# Python -> Machine Learning -> BCI Decoding

A structured, code-first course that takes you from zero programming experience to
EEG-based Brain-Computer Interface (BCI) decoding: classical pipelines, deep
learning, cross-session drift, and the 2026 research frontier.

**43 lectures (~102 hours) across 7 phases. CPU only. 8 GB RAM is enough.**

## Start here

**What this is.** A public course repository: 43 lectures in 7 phases, from the
first line of Python to EEG decoding with classical and deep models. Every lecture
has notes, runnable code, and exercises. Every phase ends with a project.

**What a BCI is.** A system that reads brain activity and turns it into a control
signal, so a person can operate a computer or a machine without moving a muscle.
This repository builds the software side: cleaning that signal and decoding the
intention behind it. If the field is new to you, read
[What is a BCI](docs/what-is-bci.md) first. It takes about 15 minutes and has no
code.

**Why it exists.** Most EEG material is either a paper or a notebook with no
explanation. Neither teaches the two things that decide whether a BCI result is
real: leakage and cross-session drift. This course is built around those failure
modes, with measured numbers instead of warnings.

**What you get.** If you finish the lectures and the projects you can load a
public EEG dataset, build a motor-imagery decoder, correct for session drift,
compare a classical pipeline against EEGNet on identical splits, and report the
result with error bars. That is the level at which a student can join a lab or
write a first paper.

---

## Contents

- [Who this is for](#who-this-is-for)
- [How the course is built](#how-the-course-is-built)
- [Course roadmap](#course-roadmap)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Phase 0: Python Foundations](#phase-0-python-foundations)
- [Phase 1: NumPy and Scientific Python](#phase-1-numpy-and-scientific-python)
- [Phase 2: Machine Learning Foundations](#phase-2-machine-learning-foundations)
- [Phase 3: EEG Signal Processing](#phase-3-eeg-signal-processing)
- [Phase 4: Classical BCI Decoding](#phase-4-classical-bci-decoding)
- [Phase 5: Deep Learning for EEG](#phase-5-deep-learning-for-eeg)
- [Phase 6: Transfer Learning and Research Frontier](#phase-6-transfer-learning-and-research-frontier)
- [Datasets](#datasets)
- [References](#references)
- [License](#license)

---

## Who this is for

- Students and engineers who want to work on EEG/BCI research and do not know
  where the real difficulty lies.
- ML practitioners moving into neuroscience who need the signal-processing half.
- Anyone who wants to reproduce published BCI baselines on a laptop.

Assumed background: 12th-grade mathematics (matrices, mean, standard deviation).
No prior programming, no GPU, no hardware.

## How the course is built

**Concept before code.** Every lecture explains what a thing does and why it
matters before showing the API. Courses that invert this order teach syntax
without understanding.

**One failure mode per phase.** The course is organised around the mistakes that
separate a working result from a publishable one:

| Phase | Failure mode taught |
| :--- | :--- |
| 2 | Data leakage: preprocessing, feature selection, grouped CV, temporal |
| 3 | Filter edge effects, and fitting ICA on the full recording |
| 4 | Cross-session drift, and MOABB splitters that silently pool sessions |
| 5 | Random-seed variance reported as improvement |

**One output per lecture.** You never finish a lecture empty-handed.

**Pinned versions.** Dependencies are pinned in [`requirements.txt`](requirements.txt)
so that results are reproducible instead of "it worked on my machine".

**Honest evaluation.** Splits, seeds, and statistical tests are part of the
curriculum, not an afterthought. A single-seed result is treated as an anecdote.

## Course roadmap

| Phase | Topic | Lectures | Hours | Status |
| :--- | :--- | :---: | :---: | :--- |
| 0 | [Python Foundations](#phase-0-python-foundations) | 5 | ~10 | Complete |
| 1 | [NumPy and Scientific Python](#phase-1-numpy-and-scientific-python) | 5 | ~10 | Complete |
| 2 | [Machine Learning Foundations](#phase-2-machine-learning-foundations) | 8 | ~22 | Complete |
| 3 | [EEG Signal Processing](#phase-3-eeg-signal-processing) | 7 | ~16 | Complete |
| 4 | [Classical BCI Decoding](#phase-4-classical-bci-decoding) | 7 | ~18 | Upcoming |
| 5 | [Deep Learning for EEG](#phase-5-deep-learning-for-eeg) | 6 | ~16 | Upcoming |
| 6 | [Transfer Learning and Research Frontier](#phase-6-transfer-learning-and-research-frontier) | 5 | ~14 | Upcoming |
| | **Total** | **43** | **~102** | |

Phase folders are published as the lectures are written. Nothing is pre-created
and left empty.

## Repository structure

```text
python-ml-bci-decoding/
├── README.md
├── requirements.txt
├── LICENSE
├── docs/
│   └── what-is-bci.md        field primer for beginners, no code
├── phase-00-python-foundations/
│   ├── README.md
│   ├── lecture-01-setup-and-first-program/
│   │   ├── notes.md          lecture notes, in order
│   │   ├── hello.py          the first program
│   │   ├── check_env.py      verifies your environment
│   │   └── exercises.py      practice tasks for this lecture
│   ├── lecture-02-variables-and-types/
│   │   ├── notes.md
│   │   ├── bmi_calculator.py
│   │   └── exercises.py
│   ├── lecture-03-lists-tuples-dicts/
│   │   ├── notes.md
│   │   ├── eeg_metadata.py
│   │   └── exercises.py
│   ├── lecture-04-loops-and-conditions/
│   │   ├── notes.md
│   │   ├── fizzbuzz_filter.py
│   │   └── exercises.py
│   ├── lecture-05-functions-and-modules/
│   │   ├── notes.md
│   │   ├── utils.py
│   │   ├── main.py
│   │   └── exercises.py
│   └── project-eeg-trial-organizer/
│       ├── README.md
│       ├── eeg_trial_organizer.py
│       └── check_project.py
├── phase-01-numpy-scientific/
│   ├── README.md
│   ├── lecture-01-numpy-arrays-vs-lists/
│   │   ├── notes.md
│   │   ├── numpy_benchmark.py
│   │   └── exercises.py
│   ├── lecture-02-indexing-slicing-and-copies/
│   │   ├── notes.md
│   │   ├── view_vs_copy_examples.py
│   │   └── exercises.py
│   ├── lecture-03-broadcasting/
│   │   ├── notes.md
│   │   ├── normalize_loop_free.py
│   │   └── exercises.py
│   ├── lecture-04-axes-reductions-and-reshaping/
│   │   ├── notes.md
│   │   ├── eeg_shape_playground.py
│   │   └── exercises.py
│   ├── lecture-05-matplotlib-and-pandas/
│   │   ├── notes.md
│   │   ├── plots_and_csv.py
│   │   └── exercises.py
│   └── project-eeg-data-explorer/
│       ├── README.md
│       ├── explorer.py
│       └── check_project.py
├── phase-02-machine-learning-foundations/
│   ├── README.md
│   ├── lecture-01-what-ml-is/
│   │   ├── notes.md
│   │   ├── ml_pipeline.py
│   │   └── exercises.py
│   ├── ...            lectures 02 to 08, same three files each
│   └── project-classification-bake-off/
│       ├── README.md
│       ├── bake_off.py
│       ├── leakage_demo.py
│       ├── report_template.md
│       └── check_project.py
└── phase-03-eeg-signal-processing/
    ├── README.md
    ├── lecture-01-brain-signals-and-eeg-basics/
    │   ├── notes.md
    │   ├── raw_eeg_plot.py
    │   └── exercises.py
    ├── lecture-02-frequency-bands-and-smr/
    │   ├── notes.md
    │   ├── erd_topomap.py
    │   └── exercises.py
    ├── lecture-03-digital-filtering/
    │   ├── notes.md
    │   ├── filter_before_after.py
    │   └── exercises.py
    ├── lecture-04-artifacts-ica-and-temporal-leakage/
    │   ├── notes.md
    │   ├── ica_and_edge_demo.py
    │   └── exercises.py
    ├── lecture-05-epoching-and-mne-workflow/
    │   ├── notes.md
    │   ├── epochs_and_erp.py
    │   └── exercises.py
    ├── lecture-06-eeg-feature-extraction/
    │   ├── notes.md
    │   ├── covariance_heatmaps.py
    │   └── exercises.py
    ├── lecture-07-covariance-in-depth/
    │   ├── notes.md
    │   └── exercises.py
    └── project-eeg-preprocessing-pipeline/
        ├── README.md
        ├── eeg_pipeline.py
        └── check_project.py
```

Each lecture folder is self-contained: notes, runnable code, and exercises.

## Quick start

Requirements: Python 3.12 or newer (NumPy 2.5 and SciPy 1.18 require it),
8 GB RAM, and about 2 GB of free disk space for datasets.

```bash
git clone https://github.com/vect-shifter/python-ml-bci-decoding.git
cd python-ml-bci-decoding

python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (cmd)
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Then verify the installation:

```bash
python phase-00-python-foundations/lecture-01-setup-and-first-program/check_env.py
```

If you only need Phase 0 and 1, install those pins instead of the full file:

```bash
python -m pip install "numpy==2.5.5" "scipy==1.18.1" "pandas==3.1.2" "matplotlib==3.11.2"
```

Deep learning packages are only needed from Phase 5 onward. On a machine without
a GPU, install the CPU build of PyTorch from a single index to avoid mismatched
wheels:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

---

## Phase 0: Python Foundations

*5 lectures, ~10 hours. No prior coding assumed.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L0.1 | [Setup and first program](phase-00-python-foundations/lecture-01-setup-and-first-program/notes.md) | Interpreter, install, VS Code, virtual environments, `pip`, reading tracebacks. Output: a program printing the NumPy version from inside `.venv`. |
| L0.2 | [Variables, types and operators](phase-00-python-foundations/lecture-02-variables-and-types/notes.md) | Variables as labels, `int`/`float`/`str`/`bool`/`None`, arithmetic and comparison operators, f-strings. Output: BMI calculator. |
| L0.3 | [Lists, tuples and dictionaries](phase-00-python-foundations/lecture-03-lists-tuples-dicts/notes.md) | 0-based and negative indexing, slicing, mutability, tuples, dictionaries, `.get()` versus `[]`. Output: `eeg_metadata.py` and 10 checker cases. |
| L0.4 | [Loops and conditions](phase-00-python-foundations/lecture-04-loops-and-conditions/notes.md) | `if`/`elif`/`else`, `for`/`while`, indentation, `enumerate`, `zip`. Output: `fizzbuzz_filter.py` and 6 checker cases. |
| L0.5 | [Functions and modules](phase-00-python-foundations/lecture-05-functions-and-modules/notes.md) | `def`, parameters, `return` versus `print`, scope, imports, writing your own module. Output: `utils.py`, `main.py` and 8 checker cases. |

**Project: [EEG Trial Organizer](phase-00-python-foundations/project-eeg-trial-organizer/README.md).**
A pure-Python structure holding 10 subjects with 3 sessions each, plus functions
to compute average trial counts, rank subjects, and report on one subject. Tests
functions, loops, dictionaries, and indexing. No ML. The project ships with a
starter file and `check_project.py`, which grades eleven criteria.

```bash
cd phase-00-python-foundations/project-eeg-trial-organizer
python eeg_trial_organizer.py
python check_project.py
```

## Phase 1: NumPy and Scientific Python

*5 lectures, ~10 hours.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L1.1 | [NumPy arrays versus lists](phase-01-numpy-scientific/lecture-01-numpy-arrays-vs-lists/notes.md) | Contiguous memory, `dtype`, vectorisation, measured speed and memory. Output: a benchmark table you measured yourself. |
| L1.2 | [Indexing, slicing, view versus copy](phase-01-numpy-scientific/lecture-02-indexing-slicing-and-copies/notes.md) | 2D slicing, views and copies (`b.base is a`), when `.copy()` is mandatory. Output: six worked view/copy examples. |
| L1.3 | [Broadcasting](phase-01-numpy-scientific/lecture-03-broadcasting/notes.md) | The three rules, `reshape(-1, 1)`, loop-free normalisation. Output: a normalisation function. |
| L1.4 | [Axes, reductions, reshaping](phase-01-numpy-scientific/lecture-04-axes-reductions-and-reshaping/notes.md) | `axis=0/1`, `keepdims`, the 3D EEG shape `(trials, channels, time)`. Output: an EEG shape playground. |
| L1.5 | [Matplotlib and pandas basics](phase-01-numpy-scientific/lecture-05-matplotlib-and-pandas/notes.md) | Object-oriented plotting, stacked EEG traces, topomaps, DataFrames, CSV export. Output: three plots and one CSV. |

**Project: [EEG Data Explorer](phase-01-numpy-scientific/project-eeg-data-explorer/README.md).**
A synthetic `(288, 22, 985)` EEG notebook with class-averaged traces, per-channel
variance, and a scalp topomap.

```bash
cd phase-01-numpy-scientific/project-eeg-data-explorer
python explorer.py
python check_project.py
```

## Phase 2: Machine Learning Foundations

*8 lectures, ~22 hours. The most important phase.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L2.1 | [What machine learning is](phase-02-machine-learning-foundations/lecture-01-what-ml-is/notes.md) | Supervised, unsupervised, self-supervised, loss, optimisation, overfitting. Output: an ML pipeline you build yourself. |
| L2.2 | [The scikit-learn pattern](phase-02-machine-learning-foundations/lecture-02-scikit-learn-pattern/notes.md) | `fit`/`predict`/`transform`, estimators, scalers, fit-on-train-only. Output: a three-model comparison table. |
| L2.3 | [Linear and logistic regression](phase-02-machine-learning-foundations/lecture-03-linear-and-logistic-regression/notes.md) | Weights, sigmoid, decision boundaries, L1/L2, the `C` parameter. Output: boundary plots for three values of `C`. |
| L2.4 | [Trees, ensembles and SVM](phase-02-machine-learning-foundations/lecture-04-trees-ensembles-svm/notes.md) | Depth versus overfitting, random forests, boosting, margins, RBF kernel. Output: an overfitting curve. |
| L2.5 | [Evaluation](phase-02-machine-learning-foundations/lecture-05-evaluation/notes.md) | Train/validation/test, balanced accuracy, ROC/AUC, kappa, `LeaveOneGroupOut`. Output: an honest versus misleading metrics table. |
| L2.6 | [Pipelines and tuning](phase-02-machine-learning-foundations/lecture-06-pipelines-and-tuning/notes.md) | `make_pipeline`, `ColumnTransformer`, grid and random search, nested CV. Output: a tuned pipeline with an honest score. |
| L2.7 | [Data leakage](phase-02-machine-learning-foundations/lecture-07-data-leakage/notes.md) | Preprocessing, selection leak (+37.5 pp measured), grouped CV, temporal leakage. Output: a leakage demo with real numbers. |
| L2.8 | [Dimensionality reduction](phase-02-machine-learning-foundations/lecture-08-dimensionality-reduction/notes.md) | PCA, explained variance, LDA, t-SNE and UMAP. Output: a variance curve and a supervised projection. |

**Project: [Classification Bake-Off](phase-02-machine-learning-foundations/project-classification-bake-off/README.md).**
Five entries, four model families plus a dummy baseline, each inside a leak-free
pipeline and scored with nested cross-validation. Includes a required leakage
demonstration and a two page report. `check_project.py` grades sixteen criteria.

```bash
cd phase-02-machine-learning-foundations/project-classification-bake-off
python bake_off.py
python leakage_demo.py
python check_project.py
```

## Phase 3: EEG Signal Processing

*7 lectures, ~16 hours. The phase that turns a recording into a table.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L3.1 | [Brain signals and EEG basics](phase-03-eeg-signal-processing/lecture-01-brain-signals-and-eeg-basics/notes.md) | Neurons, the 10-20 system, Nyquist, montages, MNE `Info` and `RawArray`. Output: a six-channel trace and a layout. |
| L3.2 | [Frequency bands and sensorimotor rhythm](phase-03-eeg-signal-processing/lecture-02-frequency-bands-and-smr/notes.md) | Delta through gamma, mu rhythm, ERD/ERS, the contralateral rule, Welch band power, P300, SSVEP. Output: an ERD topomap. |
| L3.3 | [Digital filtering](phase-03-eeg-signal-processing/lecture-03-digital-filtering/notes.md) | FIR versus IIR, the 4 to 40 Hz band-pass, 50/60 Hz notch, zero-phase filtering. Output: before and after spectra. |
| L3.4 | [Artifacts, ICA, temporal leakage](phase-03-eeg-signal-processing/lecture-04-artifacts-ica-and-temporal-leakage/notes.md) | EOG/EMG/ECG removal, train-only ICA, filter edge effects. Output: ICA components and an edge-effect demo. |
| L3.5 | [Epoching and the MNE workflow](phase-03-eeg-signal-processing/lecture-05-epoching-and-mne-workflow/notes.md) | Events, `mne.Epochs`, baseline correction, rejection, ERPs. Output: clean epochs and ERP plots. |
| L3.6 | [EEG feature extraction](phase-03-eeg-signal-processing/lecture-06-eeg-feature-extraction/notes.md) | Band power, covariance matrices, Hjorth parameters, wavelets, CSP preview. Output: covariance heatmaps. |
| L3.7 | [Covariance in depth](phase-03-eeg-signal-processing/lecture-07-covariance-in-depth/notes.md) | Symmetry, positive semi-definiteness, Ledoit-Wolf shrinkage, whitening. Output: the Phase 3 project. |

**Project: [EEG Preprocessing Pipeline](phase-03-eeg-signal-processing/project-eeg-preprocessing-pipeline/README.md).**
A reusable module:
`raw -> 4-40 Hz band-pass -> 50 Hz notch -> train-only ICA -> epoching -> shrinkage covariance`,
plus a demo notebook. Fitting ICA on the full recording fails the project. The
checker grades fifteen criteria.

```bash
cd phase-03-eeg-signal-processing/project-eeg-preprocessing-pipeline
python check_project.py
```

## Phase 4: Classical BCI Decoding

*7 lectures, ~18 hours.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L4.1 | BCI paradigms | Motor imagery, P300, SSVEP, hybrid systems, BCI illiteracy. Output: a paradigm comparison table. |
| L4.2 | Common Spatial Patterns | Generalised eigenvalues, log-variance features, FBCSP, drift sensitivity. Output: a manual CSP implementation and topomaps. |
| L4.3 | MOABB benchmarking | `BNCI2014_001`, within/cross-session/cross-subject evaluations, reading HDF5 results. Output: a benchmark table. |
| L4.4 | Riemannian geometry methods | SPD manifolds, Riemannian mean, MDM, tangent space plus logistic regression. Output: a model comparison table. |
| L4.5 | Cross-session drift | Both directions, CSP versus Riemannian decay, the MOABB splitter trap. Output: a drift table. |
| L4.6 | Drift correction | Unsupervised Euclidean alignment and Riemannian re-centering. Output: your own EA and RRC implementations. |
| L4.7 | BCI system design | The 100 ms real-time budget, sliding windows, closed-loop feedback. Output: the Phase 4 project. |

**Project: Drift Correction Study.** A four-page mini paper on three subjects of
`BNCI2014_001` comparing CSP, MDM, and tangent space, plus two drift-correction
methods evaluated in both session directions.

## Phase 5: Deep Learning for EEG

*6 lectures, ~16 hours.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L5.1 | Neural network fundamentals | Layers, activations, loss, backpropagation, SGD/Adam, CPU budgets. Output: a PyTorch MLP and loss curve. |
| L5.2 | CNNs and ConvLSTM | Temporal and spatial convolutions, pooling, BatchNorm versus LayerNorm. Output: a 1D CNN compared with CSP. |
| L5.3 | EEGNet and BCI architectures | EEGNet (~2k parameters), ShallowConvNet, DeepConvNet, FBCNet, EEG-Conformer. Output: a trained EEGNet. |
| L5.4 | Training discipline and seeds | Early stopping, EEG augmentation, five-seed mean and standard deviation. Output: a seed-sensitivity table. |
| L5.5 | Classical versus deep learning | The small-data regime, paired t-tests, permutation tests. Output: a fair comparison report. |
| L5.6 | Reproducible deep learning | Config-driven experiments, version logging, ablations. Output: the Phase 5 project. |

**Project: Deep versus Classical Bake-Off.** A reproducible CSP+LDA versus
EEGNet study on identical splits, five or more seeds, reported as mean and
standard deviation with a statistical test and an ablation. A single-seed result
fails the project.

## Phase 6: Transfer Learning and Research Frontier

*5 lectures, ~14 hours.*

| ID | Lecture | Topics and output |
| :--- | :--- | :--- |
| L6.1 | Transfer learning and probing | Frozen-backbone linear probing versus fine-tuning, cross-dataset transfer. Output: a probe versus fine-tune benchmark. |
| L6.2 | EEG foundation models | Self-supervised pretext tasks, LaBraM, BIOT, MANAS, Neuro-GPT, EEGPT, REVE. Output: feature-probe results. |
| L6.3 | Domain adaptation | Cross-subject shift, DANN, CORAL, MMD, few-shot and Riemannian adaptation. Output: before/after adaptation results. |
| L6.4 | Interpretability and ethics | SHAP/LIME, EEG saliency, artifact learning, shuffled-label checks, neuro-rights. Output: a saliency report and sanity check. |
| L6.5 | The 2026 frontier | Open problems, venues (EMBC, NER, NeurIPS, ICASSP), contributing to MNE and MOABB. Output: a paper summary. |

---

## Datasets

All course datasets are public and downloadable through MOABB or MNE.

| Dataset | Details | Status |
| :--- | :--- | :--- |
| BNCI2014_001 | 9 subjects x 2 sessions, 4 classes, 22 EEG channels, 250 Hz, 288 trials per session (82.6 MB) | Verified |
| AlexMI | Motor imagery, CPU-friendly | Verified |
| BNCI2003_004 | Motor imagery, CPU-friendly | Verified |
| BNCI2015_004 | Motor imagery, CPU-friendly | Verified |
| Zhou2016 | Motor imagery, CPU-friendly | Verified |
| Lee2019_MI, Cho2017, Schirmer2017, PhysionetMI | Available in MOABB | Not yet verified for this course |

Data is downloaded to `~/mne_data` and is excluded from this repository by
`.gitignore`.

## References

- Schalk and Wolpaw, *Brain-Computer Interfaces: Principles and Practice* -
  [free online edition](https://www.ncbi.nlm.nih.gov/books/NBK379524/)
- He and Wu (2020), Euclidean Alignment
- Zanini et al. (2018), Riemannian framework for BCI
- Jayaram and Barachant (2018), MOABB
- Lawhern et al. (2018), EEGNet
- Blankertz et al. (2008), CSP optimisation
- Stieger et al. (2021), REVE

Documentation: [MNE](https://mne.tools/stable) |
[MOABB](https://moabb.neurotechx.com/docs) |
[pyriemann](https://pyriemann.readthedocs.io) |
[braindecode](https://braindecode.org/stable) |
[scikit-learn](https://scikit-learn.org/stable/user_guide.html)

## License

MIT. See [LICENSE](LICENSE).
