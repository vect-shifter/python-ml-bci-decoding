"""Check the Python environment for this course.

Run from any folder:

    python check_env.py
    python check_env.py --strict

Without --strict the script only reports. With --strict it also exits with
status 1 when the interpreter is too old or a pinned package is missing or
has a different version, which makes it usable in a CI step.

Expected pins are the ones in requirements.txt.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import sys

MIN_PYTHON = (3, 12)

PINS = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "pandas": "3.1.2",
    "matplotlib": "3.11.2",
    "scikit-learn": "1.9.1",
    "mne": "1.13.2",
    "moabb": "1.7.2",
    "pyriemann": "0.12",
    "braindecode": "2.1.0",
    "torch": "2.15.0",
}


def interpreter_section() -> list[str]:
    version = ".".join(str(part) for part in sys.version_info[:3])
    in_venv = sys.prefix != sys.base_prefix
    lines = [
        "Interpreter",
        f"  version      {version}",
        f"  executable   {sys.executable}",
        f"  virtual env  {'yes (' + sys.prefix + ')' if in_venv else 'no'}",
        f"  platform     {platform.system()} {platform.release()}",
        f"  cpu cores    {os.cpu_count() or 'unknown'}",
    ]
    if sys.version_info[:2] < MIN_PYTHON:
        lines.append(
            f"  warning      Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required "
            "by the pinned NumPy and SciPy versions"
        )
    if not in_venv:
        lines.append("  warning      no virtual environment is active")
    return lines


def package_rows() -> tuple[list[tuple[str, str, str, str]], int]:
    rows = []
    problems = 0
    for name, required in PINS.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            rows.append((name, required, "-", "missing"))
            problems += 1
            continue
        if installed == required:
            rows.append((name, required, installed, "ok"))
        else:
            rows.append((name, required, installed, "mismatch"))
            problems += 1
    return rows, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with status 1 if the environment does not match the pins",
    )
    args = parser.parse_args()

    print("\n".join(interpreter_section()))

    rows, problems = package_rows()
    widths = [max(len(row[i]) for row in rows + [("package", "required", "installed", "status")]) for i in range(4)]
    header = ("package", "required", "installed", "status")
    print("\nPackages")
    print("  " + "  ".join(cell.ljust(width) for cell, width in zip(header, widths)))
    for name, required, installed, status in rows:
        cells = (name, required, installed, status)
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)))

    if problems:
        print(
            f"\n{problems} package(s) do not match requirements.txt."
            "\nInstall with: python -m pip install -r requirements.txt"
        )
        print("Phase 0 only needs numpy, scipy, pandas and matplotlib.")
    else:
        print("\nAll pinned packages match. Environment is ready.")

    if sys.version_info[:2] >= MIN_PYTHON and problems == 0:
        print("Result: pass")
        return 0

    print("Result: incomplete")
    return 1 if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
