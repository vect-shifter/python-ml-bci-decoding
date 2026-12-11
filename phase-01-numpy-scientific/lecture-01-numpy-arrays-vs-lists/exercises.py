"""Exercises for Lecture L1.1: NumPy arrays versus lists.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import time

import numpy as np


# ---------------------------------------------------------------- Exercise 1
# Two 1D arrays of 10,000 zeros. Only the dtype differs.
arr_64 = None  # TODO: np.zeros(10_000, dtype=np.float64)
arr_32 = None  # TODO: np.zeros(10_000, dtype=np.float32)


# ---------------------------------------------------------------- Exercise 2
def z_score_1d(arr):
    """Return (arr - mean) / std as a NumPy array. No Python loops."""
    # TODO: one vectorised line
    pass


# ---------------------------------------------------------------- Exercise 3
def celsius_to_fahrenheit(temps_c):
    """Convert Celsius to Fahrenheit: F = C * 9 / 5 + 32, all at once."""
    # TODO: one vectorised line
    pass


# ---------------------------------------------------------------- Exercise 4
def benchmark_multiply(n=100_000, repeats=15):
    """Time list comprehension versus vectorised multiply.

    Return (list_ms, numpy_ms, speedup) where speedup = list_ms / numpy_ms
    and both times are the mean milliseconds per call.
    """
    py_list = [float(i) for i in range(n)]
    np_arr = np.arange(n, dtype=np.float64)

    # TODO: time [x * 2.5 for x in py_list] and np_arr * 2.5, then return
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

    # ------------------------------------------------------------ exercise 1
    check(
        "1a both arrays created with the right dtype",
        arr_64 is not None
        and arr_32 is not None
        and arr_64.dtype == np.float64
        and arr_32.dtype == np.float32,
        f"expected float64 and float32, got "
        f"{None if arr_64 is None else arr_64.dtype!r} and "
        f"{None if arr_32 is None else arr_32.dtype!r}",
    )

    sizes_ok = (
        arr_64 is not None
        and arr_32 is not None
        and arr_64.nbytes == 80_000
        and arr_32.nbytes == 40_000
    )
    check(
        "1b float32 uses exactly half the bytes",
        sizes_ok,
        f"expected 80000 and 40000 bytes, got "
        f"{None if arr_64 is None else arr_64.nbytes!r} and "
        f"{None if arr_32 is None else arr_32.nbytes!r}",
    )

    # ------------------------------------------------------------ exercise 2
    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    z = None
    z_error = None
    try:
        z = z_score_1d(x)
    except Exception as exc:
        z_error = f"{type(exc).__name__}: {exc}"

    stats_ok = (
        z is not None
        and isinstance(z, np.ndarray)
        and abs(float(np.mean(z))) < 1e-9
        and abs(float(np.std(z)) - 1.0) < 1e-9
    )
    check(
        "2a z-score has mean 0 and std 1",
        stats_ok,
        f"expected mean 0 and std 1, got {z!r}"
        + (f" (error: {z_error})" if z_error else ""),
    )

    values_ok = (
        z is not None
        and isinstance(z, np.ndarray)
        and np.allclose(
            np.asarray(z), (x - x.mean()) / x.std(), atol=1e-9
        )
    )
    check(
        "2b z-score matches the formula element by element",
        values_ok,
        f"expected {(x - x.mean()) / x.std()!r}, got {z!r}",
    )

    # ------------------------------------------------------------ exercise 3
    c = np.array([0.0, 20.0, 37.0, 100.0])
    f = None
    f_error = None
    try:
        f = celsius_to_fahrenheit(c)
    except Exception as exc:
        f_error = f"{type(exc).__name__}: {exc}"

    fahrenheit_ok = (
        f is not None
        and isinstance(f, np.ndarray)
        and np.allclose(np.asarray(f), [32.0, 68.0, 98.6, 212.0])
    )
    check(
        "3 four temperatures convert to 32, 68, 98.6, 212",
        fahrenheit_ok,
        f"expected [32.0, 68.0, 98.6, 212.0], got {f!r}"
        + (f" (error: {f_error})" if f_error else ""),
    )

    # ------------------------------------------------------------ exercise 4
    result = None
    bench_error = None
    try:
        result = benchmark_multiply()
    except Exception as exc:
        bench_error = f"{type(exc).__name__}: {exc}"

    shape_ok = (
        result is not None
        and isinstance(result, tuple)
        and len(result) == 3
        and all(isinstance(value, float) for value in result)
    )
    check(
        "4a benchmark returns three floats",
        shape_ok,
        f"expected (list_ms, numpy_ms, speedup) as floats, got {result!r}"
        + (f" (error: {bench_error})" if bench_error else ""),
    )

    speedup_ok = (
        shape_ok and result[2] > 2.0 and result[1] < result[0]
    )
    check(
        "4b NumPy is more than twice as fast",
        speedup_ok,
        f"expected a speedup above 2, got "
        f"{None if not shape_ok else round(result[2], 2)!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L1.1 complete. Move on to L1.2.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
