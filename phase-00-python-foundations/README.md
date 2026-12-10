# Phase 0 - Python Foundations

*5 lectures, ~10 hours. No prior coding assumed.*

This phase exists because every later phase assumes you can read a file, run it,
and understand the error when it fails. There is no shortcut: a student who
cannot debug a `ModuleNotFoundError` will lose a week in Phase 3 and conclude that
EEG is impossible.

New to the field? Read [What is a BCI](../docs/what-is-bci.md) first. It explains
the goal in about 15 minutes, without code.

## Lectures

| ID | Lecture | Topics | Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| L0.1 | [Setup and first program](lecture-01-setup-and-first-program/notes.md) | Interpreter, installation, VS Code, virtual environments, pip, tracebacks | `hello.py` printing the NumPy version inside `.venv` | Published |
| L0.2 | [Variables, types and operators](lecture-02-variables-and-types/notes.md) | Labels versus values, `int`/`float`/`str`/`bool`/`None`, arithmetic and comparison operators, f-strings | `bmi_calculator.py` and 8 checks | Published |
| L0.3 | [Lists, tuples and dictionaries](lecture-03-lists-tuples-dicts/notes.md) | 0-based and negative indexing, slicing, mutability, tuples, dictionaries, `.get()` versus `[]` | `eeg_metadata.py` and 10 checks | Published |
| L0.4 | [Loops and conditions](lecture-04-loops-and-conditions/notes.md) | `if`/`elif`/`else`, `for`/`while`, indentation, `range()`, `enumerate`, `zip` | `fizzbuzz_filter.py` and 6 checks | Published |
| L0.5 | [Functions and modules](lecture-05-functions-and-modules/notes.md) | `def`, parameters, defaults, `return` versus `print`, scope, imports, writing a module | `utils.py`, `main.py` and 8 checks | Published |

Every lecture folder has notes, at least one runnable file, and an `exercises.py`
with a PASS or FAIL checker. Run the checker as often as you like; it does not
stop at the first mistake.

## Project: EEG Trial Organizer

Ten subjects, three sessions each, in one dictionary. Four functions compute the
average per subject, find the best subject, and report on one subject without
crashing when it is missing.

Start with the [project README](project-eeg-trial-organizer/README.md), then work
in the project folder:

```bash
cd project-eeg-trial-organizer
python eeg_trial_organizer.py
python check_project.py
```

The starter runs and tells you which parts are unfinished. The checker grades
eleven criteria and turns into `11/11 checks passed` when the project is complete.

Pass criteria:

```text
[ ] Data is a single dictionary of ten subjects with three sessions each
[ ] Every computation is a function that returns a value
[ ] Printing happens only in main()
[ ] No function mutates the input dictionary
[ ] Code runs on a fresh clone with only the Phase 0 dependencies
```

## After Phase 0

You can read and write short Python programs, debug a traceback, and organise data
in the containers that MNE and MOABB return. Phase 1 replaces those containers
with NumPy arrays and measures why arrays are faster.
