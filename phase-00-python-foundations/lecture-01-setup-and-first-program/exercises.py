"""Exercises for Lecture 1: setup and first program.

Run:

    python exercises.py

Complete the five task functions. Each one has a TODO and a docstring that
states exactly what to return. Do not edit the check_ functions or main();
they are the answer key.

Every task is about the things this lecture covered: which interpreter is
running your code, how output is formatted, how packages are installed, and
how to name an error correctly.
"""

from __future__ import annotations

import sys


def task_1_interpreter():
    """Return the (major, minor) version of the interpreter running this file.

    Expected shape: a tuple of two ints, e.g. (3, 12).
    Hint: sys.version_info is a named tuple; slice it.
    """
    # TODO
    return ()


def task_2_three_lines():
    """Return one string that prints as exactly three lines:

        Hello, BCI
        Lecture 1
        <your name>

    Hint: one string with two \\n characters, not three separate strings.
    """
    # TODO
    return ""


def task_3_pip_command():
    """Return the command that installs requirements.txt into the active
    environment, using the same interpreter that is running this file.

    The first token must be sys.executable (or one of "python", "python3",
    "py"), and the command must contain "-m pip install -r requirements.txt".
    Hint: an f-string.
    """
    # TODO
    return ""


def task_4_numpy_version():
    """Return the version of NumPy that is importable right now.

    Expected shape: a string such as "2.5.5" — the version this course pins.
    Hint: import numpy inside this function and read its __version__ attribute.
    If the import fails, the traceback is part of the exercise.
    """
    # TODO
    return ""


def task_5_error_name():
    """This line raises an error:

        value = int("seventy")

    Return the name of the exception type as a string, e.g. "TypeError".
    Hint: reproduce it in a scratch file and read the last line of the traceback.
    """
    # TODO
    return ""


def check_1(value):
    return value == sys.version_info[:2]


def check_2(value):
    if not isinstance(value, str):
        return False
    lines = value.splitlines()
    return len(lines) == 3 and all(line.strip() for line in lines) and lines[0] == "Hello, BCI"


def check_3(value):
    if not isinstance(value, str):
        return False
    parts = value.split()
    if len(parts) < 2:
        return False
    starts_right = parts[0] == sys.executable or parts[0] in {"python", "python3", "py"}
    return starts_right and " ".join(parts[1:]) == "-m pip install -r requirements.txt"


def check_4(value):
    return isinstance(value, str) and value.strip() == "2.5.5"


def check_5(value):
    return isinstance(value, str) and value.strip().lower() == "valueerror"


CHECKS = [
    ("task_1_interpreter", task_1_interpreter, check_1),
    ("task_2_three_lines", task_2_three_lines, check_2),
    ("task_3_pip_command", task_3_pip_command, check_3),
    ("task_4_numpy_version", task_4_numpy_version, check_4),
    ("task_5_error_name", task_5_error_name, check_5),
]


def main() -> int:
    passed = 0
    for name, task, check in CHECKS:
        try:
            value = task()
            ok = check(value)
        except Exception as exc:  # a broken task should not hide the others
            value = f"{type(exc).__name__}: {exc}"
            ok = False
        print(f"{'PASS' if ok else 'FAIL'}  {name:<20} -> {value!r}")
        passed += ok

    total = len(CHECKS)
    print(f"\n{passed}/{total} tasks passed")
    if passed == total:
        print("Lecture 1 complete. Move on to L0.2.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
