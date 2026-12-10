# Phase 0 Project: EEG Trial Organizer

**Phase 0: Python Foundations** | Pure Python, no NumPy or pandas | ~3 hours
**Requires:** L0.1 to L0.5, especially [L0.5 Functions and modules](../lecture-05-functions-and-modules/notes.md)

## What this project is

A small command-line script that stores the number of valid trials for ten
subjects, three sessions each, and reports the average per subject plus the best
subject. The data is a dictionary of lists. The four required functions use
loops, `if`, `.get()`, f-strings, and `return`, which is everything from Phase 0.

## Why it exists

Two numbers decide whether an EEG result is trustworthy: how many trials survived
cleaning, and whether the number is similar across sessions. A subject with 288
trials in session 1 and 250 in session 2 is a warning, because the two sessions are
no longer comparable. Before any machine learning, you build the small piece of
code that reads trial counts and turns them into a table a human can inspect.

The project also tests the habits that matter more than syntax:

- one dictionary, not ten variables named `s001`, `s002`, ...
- functions that return values instead of printing them
- printing only in `main()`, where a human reads the output
- no function edits the input data

Those four habits are the difference between a script that can grow into a
pipeline and a script that has to be rewritten at Phase 3.

## What you get

A working `eeg_trial_organizer.py` that prints a trial table, names the subject
with the highest average, and handles a missing subject without crashing. The
checker `check_project.py` grades eleven criteria, including whether your
functions printed anything and whether the input dictionary changed.

---

## The data

The starter file already contains this dictionary. Keep the values as they are:

```python
subjects_data = {
    "S001": [288, 280, 286],
    "S002": [270, 275, 268],
    "S003": [288, 288, 284],
    "S004": [260, 255, 265],
    "S005": [282, 279, 285],
    "S006": [250, 262, 258],
    "S007": [288, 286, 288],
    "S008": [274, 270, 276],
    "S009": [266, 269, 272],
    "S010": [280, 284, 278],
}
```

Each key is a subject ID. Each value is a list of three session counts. The shape
is the same as a subject entry in a MOABB results file, where one number per
session is recorded per condition.

## Required functions

Open `eeg_trial_organizer.py` and finish these four functions. Keep the names and
the signatures exactly as written, because the checker calls them by name.

### `compute_average(trials_list)`

Takes one list, for example `[288, 280, 286]`, and returns the average as a
number. It must return the value, not print it.

### `compute_all_averages(data)`

Takes the whole dictionary and returns a new dictionary with one average per
subject:

```python
{
    "S001": 284.6666666666667,
    "S002": 271.0,
    ...
}
```

The input dictionary must not change. Build a new one inside the function.

### `find_best_subject(averages)`

Takes the averages dictionary and returns a tuple:

```python
("S007", 287.3333333333333)
```

The first item is the subject ID, the second is its average. Compare values, not
strings, and do not hardcode `"S007"`.

### `get_subject_report(data, subject_id)`

Uses `data.get(subject_id)` so a missing subject returns exactly:

```text
Subject S099 not found.
```

For a subject that exists, return one readable line with all three session counts
and the average rounded to two decimals, for example:

```text
S001: sessions [288, 280, 286], average 284.67
```

The exact wording of the existing-subject line is up to you. The checker looks for
the three counts and the rounded average.

## Expected output

When all four functions are finished, `python eeg_trial_organizer.py` prints:

```text
Subject   Avg Trials
-------   ----------
S001      284.67
S002      271.00
S003      286.67
S004      260.00
S005      282.00
S006      256.67
S007      287.33
S008      273.33
S009      269.00
S010      280.67

Best subject: S007 (287.33 avg trials)
Missing check: Subject S099 not found.
```

Before the functions are written, the starter prints a short message saying what
is missing and stops cleanly. It does not crash with a traceback.

## How to run it

From this folder:

```bash
python eeg_trial_organizer.py
```

Then grade it:

```bash
python check_project.py
```

The grader imports your file, calls the four functions, and prints PASS or FAIL
for each criterion. It runs every check even after a failure, so one run shows the
full list.

## Pass criteria

The project is complete when `check_project.py` prints `11/11 checks passed`.

```text
[ ] subjects_data is one dictionary with the ten given subjects
[ ] every subject has three integer session counts
[ ] compute_average returns the correct mean
[ ] compute_average works for a single-session list
[ ] compute_all_averages returns the correct averages
[ ] compute_all_averages returns a new dictionary
[ ] find_best_subject returns the subject and the value as a tuple
[ ] a missing subject returns "Subject S099 not found."
[ ] an existing subject's report includes the sessions and the average
[ ] no required function prints
[ ] subjects_data is unchanged after all calls
```

If you get stuck, read the FAIL line. Each one names the function and shows what
it actually returned.

## Stretch goals

These are optional and are not graded:

1. Move `compute_average` into `utils.py` from L0.5 and import it here.
2. Add `filter_low_subjects(averages, min_trials=275)` that returns the subject
   IDs below the threshold.
3. Add a session spread column: the difference between the highest and lowest
   session for each subject. The subject with the largest spread is the one whose
   sessions are least consistent.
4. Read the data from a CSV file with the `csv` module instead of writing it in
   the source file. Handle a missing file with a clear message.

## What it prepares you for

Phase 1 replaces the lists with NumPy arrays and the loops with array operations.
Phase 3 computes per-trial features and stores counts in exactly this shape.
Phase 4 reads MOABB results, which are dictionaries of subject-level scores. The
structure does not change much; only the amount of data does.

The next phase starts with L1.1, NumPy arrays versus lists, listed in the
[course roadmap](../../README.md#phase-1-numpy-and-scientific-python).
