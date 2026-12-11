"""Exercises for Lecture L1.3: broadcasting.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np


# ---------------------------------------------------------------- Exercise 1
# Predict the result shape of each pair, or write the string "ERROR" if NumPy
# would raise ValueError.
shape_1 = None  # TODO: (4, 3) + (3,)
shape_2 = None  # TODO: (4, 3) + (4,)
shape_3 = None  # TODO: (4, 3) + (4, 1)
shape_4 = None  # TODO: (288, 22, 985) - (288, 22, 1)


# ---------------------------------------------------------------- Exercise 2
def subtract_row_offsets(mat, row_offsets):
    """Subtract row_offsets[i] from every element of row i.

    mat has shape (n_rows, n_cols), row_offsets has shape (n_rows,).
    Use reshape(-1, 1) and no Python loops.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 3
def normalize_columns(X):
    """Return X with every column standardised to mean 0 and std 1."""
    # TODO
    pass


def normalize_rows(X):
    """Return X with every row standardised to mean 0 and std 1."""
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 4
def pairwise_sum(a, b):
    """Return the (len(a), len(b)) matrix where out[i, j] = a[i] + b[j].

    Use a.reshape(-1, 1) + b, no loops.
    """
    # TODO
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
    predicted = [
        ("1a (4, 3) + (3,) gives (4, 3)", shape_1, (4, 3)),
        ("1b (4, 3) + (4,) fails", shape_2, "ERROR"),
        ("1c (4, 3) + (4, 1) gives (4, 3)", shape_3, (4, 3)),
        ("1d EEG minus a channel axis keeps its shape", shape_4, (288, 22, 985)),
    ]
    for label, got, expected in predicted:
        check(label, got == expected, f"expected {expected!r}, got {got!r}")

    # ------------------------------------------------------------ exercise 2
    M = np.array([[10, 20, 30], [100, 200, 300], [1, 2, 3], [5, 6, 7]])
    offsets = np.array([10, 100, 1, 5])
    expected = np.array([[0, 10, 20], [0, 100, 200], [0, 1, 2], [0, 1, 2]])

    out = None
    out_error = None
    try:
        out = subtract_row_offsets(M, offsets)
    except Exception as exc:
        out_error = f"{type(exc).__name__}: {exc}"

    check(
        "2 every row has its own offset subtracted",
        out is not None and np.array_equal(out, expected),
        f"expected {expected.tolist()}, got {out!r}"
        + (f" (error: {out_error})" if out_error else ""),
    )

    # ------------------------------------------------------------ exercise 3
    rng = np.random.default_rng(42)
    X = rng.normal(25.0, 8.0, size=(6, 4))

    Xc = None
    Xr = None
    norm_error = None
    try:
        Xc = normalize_columns(X)
        Xr = normalize_rows(X)
    except Exception as exc:
        norm_error = f"{type(exc).__name__}: {exc}"

    col_mean_ok = (
        Xc is not None
        and getattr(Xc, "shape", None) == (6, 4)
        and np.allclose(Xc.mean(axis=0), 0.0, atol=1e-9)
    )
    check(
        "3a column means are zero",
        col_mean_ok,
        f"expected shape (6, 4) with column means 0, got "
        f"{None if Xc is None else np.round(Xc.mean(axis=0), 6)!r}"
        + (f" (error: {norm_error})" if norm_error else ""),
    )

    col_std_ok = Xc is not None and np.allclose(Xc.std(axis=0), 1.0, atol=1e-9)
    check(
        "3b column stds are one",
        col_std_ok,
        f"expected column stds of 1, got "
        f"{None if Xc is None else np.round(Xc.std(axis=0), 6)!r}",
    )

    row_mean_ok = (
        Xr is not None
        and getattr(Xr, "shape", None) == (6, 4)
        and np.allclose(Xr.mean(axis=1), 0.0, atol=1e-9)
    )
    check(
        "3c row means are zero",
        row_mean_ok,
        f"expected shape (6, 4) with row means 0, got "
        f"{None if Xr is None else np.round(Xr.mean(axis=1), 6)!r}",
    )

    row_std_ok = Xr is not None and np.allclose(Xr.std(axis=1), 1.0, atol=1e-9)
    check(
        "3d row stds are one",
        row_std_ok,
        f"expected row stds of 1, got "
        f"{None if Xr is None else np.round(Xr.std(axis=1), 6)!r}",
    )

    # ------------------------------------------------------------ exercise 4
    ps = None
    ps_error = None
    try:
        ps = pairwise_sum(np.array([1, 2, 3]), np.array([10, 20, 30, 40]))
    except Exception as exc:
        ps_error = f"{type(exc).__name__}: {exc}"

    expected_ps = np.array(
        [[11, 21, 31, 41], [12, 22, 32, 42], [13, 23, 33, 43]]
    )
    check(
        "4 the pairwise sum table has shape (3, 4) and the right values",
        ps is not None
        and getattr(ps, "shape", None) == (3, 4)
        and np.array_equal(ps, expected_ps),
        f"expected {expected_ps.tolist()}, got {ps!r}"
        + (f" (error: {ps_error})" if ps_error else ""),
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L1.3 complete. Move on to L1.4.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
