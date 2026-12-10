"""Exercises for Lecture L0.5: functions and modules.

Run:

    python exercises.py

Complete each function body by replacing `pass` with your code. Do not edit
anything below the "self-check" line. The checker prints PASS or FAIL for each
check and keeps going, so you can see all eight results in one run.
"""

import math


# ---------------------------------------------------------------- Exercise 1
def double(x):
    """Return x multiplied by 2."""
    # TODO: return x * 2
    pass


# ---------------------------------------------------------------- Exercise 2
def scale_value(x, factor=2):
    """Return x multiplied by factor. The default factor is 2."""
    # TODO: return x * factor
    pass


# ---------------------------------------------------------------- Exercise 3
def compute_mean(values):
    """Return the arithmetic mean of a non-empty list of numbers."""
    # TODO: return sum(values) / len(values)
    pass


# ---------------------------------------------------------------- Exercise 4
def filter_valid(values, low=0, high=100):
    """Return a new list with only the values inside [low, high]."""
    # TODO: build a new list; do not change the input list
    pass


# ---------------------------------------------------------------- Exercise 5
def hypotenuse(a, b):
    """Return sqrt(a ** 2 + b ** 2), using math.sqrt."""
    # TODO: return math.sqrt(a ** 2 + b ** 2)
    pass


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    check(
        "1 double returns",
        double(5) == 10 and double(-3) == -6,
        f"expected 10 and -6, got {double(5)!r} and {double(-3)!r}",
    )
    check(
        "2a scale_value default factor",
        scale_value(5) == 10,
        f"expected 10 when factor is omitted, got {scale_value(5)!r}",
    )
    check(
        "2b scale_value explicit factor",
        scale_value(5, 3) == 15,
        f"expected 15 when factor is 3, got {scale_value(5, 3)!r}",
    )

    mean_value = compute_mean([10, 20, 30, 40])
    check(
        "3 compute_mean",
        isinstance(mean_value, (int, float)) and abs(mean_value - 25.0) < 1e-9,
        f"expected 25.0, got {mean_value!r}",
    )

    raw = [45, -10, 82, 105, 67, 0]
    cleaned = filter_valid(raw)
    check(
        "4a filter_valid default bounds",
        cleaned == [45, 82, 67, 0],
        f"expected [45, 82, 67, 0], got {cleaned!r}",
    )
    check(
        "4b filter_valid keeps the input unchanged",
        isinstance(cleaned, list) and raw == [45, -10, 82, 105, 67, 0],
        f"raw became {raw!r}; build a new list instead of editing the input",
    )
    check(
        "4c filter_valid custom bounds",
        filter_valid(raw, low=50, high=100) == [82, 67],
        f"expected [82, 67], got {filter_valid(raw, low=50, high=100)!r}",
    )

    height = hypotenuse(3, 4)
    check(
        "5 hypotenuse",
        isinstance(height, (int, float))
        and abs(height - 5.0) < 1e-9
        and abs(hypotenuse(5, 12) - 13.0) < 1e-9,
        f"expected 5.0 from (3, 4), got {height!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L0.5 complete. Move on to the Phase 0 project.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
