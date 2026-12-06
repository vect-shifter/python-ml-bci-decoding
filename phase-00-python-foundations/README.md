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
| L0.2 | [Variables, types and operators](lecture-02-variables-and-types/notes.md) | Labels versus values, `int`/`float`/`str`/`bool`/`None`, arithmetic and comparison operators, f-strings | BMI calculator | Published |
| L0.3 | Lists, tuples and dictionaries | 0-based indexing, slicing, mutability, `.get()` versus `[]` | EEG metadata structure | Upcoming |
| L0.4 | Loops and conditions | `if`/`elif`/`else`, `for`/`while`, indentation, `enumerate`, `zip` | FizzBuzz plus a data filter | Upcoming |
| L0.5 | Functions and modules | `def`, parameters, `return` versus `print`, scope, imports | Reusable `utils.py` | Upcoming |

## Project: EEG Trial Organizer

A dictionary describing 10 subjects with 3 sessions each, and functions that:

- count the total number of trials,
- compute the average number of trials per session for a subject,
- return the subject with the highest average.

No NumPy, no machine learning. The project exists to test functions, loops,
dictionaries, and indexing on data that looks like the recordings used later.

Pass criteria:

```text
[ ] Data is a single nested dict, not 10 separate variables
[ ] Every computation is a function that returns a value
[ ] Printing happens only in main()
[ ] No function mutates the input dict
[ ] Code runs on a fresh clone with only the Phase 0 dependencies
```
