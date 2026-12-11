# Phase 1 - NumPy and Scientific Python

*5 lectures, ~12 hours. The phase where arrays stop being intimidating.*

This phase is the toolbox. Every later phase loads a recording, cuts it into
trials, computes a feature and hands it to a model, and all four steps happen on
NumPy arrays. The lectures move in one direction: build an array, take pieces out
of it, combine arrays of different shapes, reduce along an axis, then draw the
result and put it in a table.

New here? Read [What is a BCI](../docs/what-is-bci.md) first, then
[Phase 0](../phase-00-python-foundations/README.md) if Python is new to you.

## Before you start

- Python 3.12 or newer, with the dependencies from
  [`requirements.txt`](../requirements.txt) installed in a virtual environment.
- Variables, lists, loops, functions and imports. Phase 0 covers this.
- About 7 hours for the readings plus the exercises, and 4 hours for the project.

```bash
python -m pip install -r requirements.txt
```

## Lectures

| ID | Lecture | Topics | Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| L1.1 | [NumPy arrays and lists](lecture-01-numpy-arrays-vs-lists/notes.md) | Contiguous memory, `dtype`, `nbytes`, vectorisation, measured speed and memory | `numpy_benchmark.py` and 7 checks | Published |
| L1.2 | [Indexing, slicing and copies](lecture-02-indexing-slicing-and-copies/notes.md) | 2D indexing, slices with a step, boolean masks, fancy indexing, views versus copies, `np.shares_memory` | `view_vs_copy_examples.py` and 11 checks | Published |
| L1.3 | [Broadcasting](lecture-03-broadcasting/notes.md) | The three rules, `reshape(-1, 1)`, column and row normalisation, the square array trap | `normalize_loop_free.py` and 10 checks | Published |
| L1.4 | [Axes, reductions and reshaping](lecture-04-axes-reductions-and-reshaping/notes.md) | `axis=0/1/2`, `keepdims=True`, the `(trials, channels, time)` layout, `reshape`, `transpose`, `np.newaxis` | `eeg_shape_playground.py` and 8 checks | Published |
| L1.5 | [Matplotlib and pandas](lecture-05-matplotlib-and-pandas/notes.md) | Object-oriented figures, stacked traces, bar charts, topomaps, DataFrames, groupby, CSV export | `plots_and_csv.py` and 12 checks | Published |

Every folder has notes, at least one runnable file, and an `exercises.py` with a
PASS or FAIL checker that keeps going after a failure.

## How each lecture is organised

1. What the lecture is, why it comes at this point, what you can do afterwards, and
   where it leads. Read this first, it is four short paragraphs.
2. Parts with explanations and small code examples.
3. A lecture output: one script that you build, run, and compare against the
   printed output in the notes.
4. Mistakes to expect, a checkpoint list, and the exercises.

Every lecture works on synthetic data with a fixed seed, so you can run the code
before you have downloaded anything, and the numbers in the notes are the numbers
you should see.

## Order of work

Do them in order. L1.2 assumes the shapes from L1.1, L1.3 assumes slicing, L1.4
uses the `keepdims` idea introduced in L1.3, and L1.5 plots the arrays from L1.4.

| If you have | Do this |
| :--- | :--- |
| 1 hour | L1.1, including the benchmark |
| 3 hours | L1.1 and L1.2, including exercises |
| A weekend | L1.1 to L1.4 |
| A week | Everything plus the project |

## Project: EEG Data Explorer

Build a synthetic motor imagery dataset with the exact dimensions of the
BNCI2014_001 benchmark, `(288, 22, 985)`, then explore it: standardise every
trace, average by class, compute per-channel variance, draw three figures and
export a summary CSV.

```bash
cd project-eeg-data-explorer
python explorer.py
python check_project.py
```

Start with the [project README](project-eeg-data-explorer/README.md). The checker
grades eighteen criteria, including the untouched raw array, the contralateral
contrast, and the CSV round trip.

## What you can do when this phase is done

- Explain why an array beats a list for a million numbers, and measure it.
- Read `shape`, `dtype` and `nbytes` and estimate memory before loading a file.
- Slice any array and say whether the result is a view or a copy.
- Normalise columns, rows, or channels without a loop.
- Reduce along any axis and say what the output shape will be.
- Move between `(trials, channels, time)` and a flat feature table.
- Draw a waveform, a bar chart and a scalp map with labelled axes.
- Build a DataFrame, group it by class, and export it without an index column.

## After Phase 1

Phase 2 is machine learning. The arrays stay the same and the question changes:
given a feature matrix, how do you measure whether a model learned something
rather than memorising the training set. The `(288, 21670)` table from L1.4 is
the input, and leakage is the enemy.
