"""Exercises for Lecture L1.2: indexing, slicing, views and copies.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np

# ---------------------------------------------------------------- Exercise 1
M = np.arange(1, 17).reshape(4, 4)
# M = [[ 1,  2,  3,  4],
#      [ 5,  6,  7,  8],
#      [ 9, 10, 11, 12],
#      [13, 14, 15, 16]]

row_2 = None       # TODO: entire row 2, expected [9, 10, 11, 12]
col_3 = None       # TODO: entire column 3, expected [4, 8, 12, 16]
center_2x2 = None  # TODO: rows 1 to 2, columns 1 to 2, expected [[6, 7], [10, 11]]


# ---------------------------------------------------------------- Exercise 2
# Every value in M that is at least 10, as a 1D array.
values_ge_10 = None  # TODO


# ---------------------------------------------------------------- Exercise 3
# True if the operation returns a view that shares memory with base_arr,
# False if it returns an independent copy.
base_arr = np.arange(12).reshape(3, 4)

slice_is_view = None   # TODO: base_arr[:2, :]
copy_is_view = None    # TODO: base_arr[:2, :].copy()
transp_is_view = None  # TODO: base_arr.T
mask_is_view = None    # TODO: base_arr[base_arr > 4]
fancy_is_view = None   # TODO: base_arr[[0, 2]]


# ---------------------------------------------------------------- Exercise 4
def safe_zero_first_col(mat):
    """Return a new array equal to `mat` with column 0 set to zero.

    The input array must not be modified.
    """
    # TODO: copy, zero the column, return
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
        "1a row 2 is 9, 10, 11, 12",
        row_2 is not None and np.array_equal(row_2, [9, 10, 11, 12]),
        f"expected [9, 10, 11, 12], got {row_2!r}",
    )
    check(
        "1b column 3 is 4, 8, 12, 16",
        col_3 is not None and np.array_equal(col_3, [4, 8, 12, 16]),
        f"expected [4, 8, 12, 16], got {col_3!r}",
    )
    check(
        "1c centre block is 2 by 2",
        center_2x2 is not None
        and np.array_equal(center_2x2, [[6, 7], [10, 11]]),
        f"expected [[6, 7], [10, 11]], got {center_2x2!r}",
    )

    # ------------------------------------------------------------ exercise 2
    mask_ok = (
        values_ge_10 is not None
        and np.array_equal(values_ge_10, [10, 11, 12, 13, 14, 15, 16])
    )
    check(
        "2 mask keeps 10 and above",
        mask_ok,
        f"expected [10, 11, 12, 13, 14, 15, 16], got {values_ge_10!r}",
    )

    # ------------------------------------------------------------ exercise 3
    check(
        "3a a basic slice is a view",
        slice_is_view is True,
        f"expected True, got {slice_is_view!r}",
    )
    check(
        "3b .copy() is a copy",
        copy_is_view is False,
        f"expected False, got {copy_is_view!r}",
    )
    check(
        "3c a transpose is a view",
        transp_is_view is True,
        f"expected True, got {transp_is_view!r}",
    )
    check(
        "3d a boolean mask is a copy",
        mask_is_view is False,
        f"expected False, got {mask_is_view!r}",
    )
    check(
        "3e fancy indexing is a copy",
        fancy_is_view is False,
        f"expected False, got {fancy_is_view!r}",
    )

    # ------------------------------------------------------------ exercise 4
    original = np.array([[1, 2, 3], [4, 5, 6]])
    snapshot = original.copy()

    out = None
    out_error = None
    try:
        out = safe_zero_first_col(original)
    except Exception as exc:
        out_error = f"{type(exc).__name__}: {exc}"

    values_ok = out is not None and np.array_equal(out, [[0, 2, 3], [0, 5, 6]])
    check(
        "4a column 0 is zeroed in the returned array",
        values_ok,
        f"expected [[0, 2, 3], [0, 5, 6]], got {out!r}"
        + (f" (error: {out_error})" if out_error else ""),
    )

    untouched_ok = out is not None and np.array_equal(original, snapshot)
    check(
        "4b the input array was not modified",
        untouched_ok,
        f"expected the input to stay {snapshot.tolist()}, got "
        f"{original.tolist()}. Copy it before writing.",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L1.2 complete. Move on to L1.3.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
