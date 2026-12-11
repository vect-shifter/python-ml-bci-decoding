"""Exercises for Lecture L1.4: axes, reductions and reshaping.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np

# Synthetic 3D EEG tensor: 20 trials, 6 channels, 250 time points.
rng = np.random.default_rng(42)
X = rng.normal(loc=5.0, scale=12.0, size=(20, 6, 250))


# ---------------------------------------------------------------- Exercise 1
# Mean across trials, so that one waveform per channel is left.
erp = None  # TODO: shape should be (6, 250)


# ---------------------------------------------------------------- Exercise 2
# Variance over time, so that one power value per trial and channel is left.
trial_power = None  # TODO: shape should be (20, 6)


# ---------------------------------------------------------------- Exercise 3
def center_over_time(eeg):
    """Subtract each (trial, channel) time mean, so every trace has mean 0.

    Use axis=2 with keepdims=True. No Python loops.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 4
def apply_car_3d(eeg):
    """Common average reference: subtract the channel mean at every moment.

    Use axis=1 with keepdims=True. No Python loops.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 5
# Flatten channels and time into one feature row per trial: (20, 1500).
X_flat = None  # TODO

# Add a singleton axis at position 1 for a 2D CNN: (20, 1, 6, 250).
X_4d = None  # TODO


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
    erp_shape = getattr(erp, "shape", None)
    check(
        "1a the trial average has shape (6, 250)",
        erp_shape == (6, 250),
        f"expected (6, 250), got {erp_shape!r}",
    )
    erp_ok = (
        erp_shape == (6, 250)
        and np.allclose(np.asarray(erp), X.mean(axis=0), atol=1e-9)
    )
    check(
        "1b it really is the mean over axis 0",
        erp_ok,
        "the values do not match X.mean(axis=0). Check which axis you "
        "collapsed: axis 0 is the trial axis.",
    )

    # ------------------------------------------------------------ exercise 2
    power_shape = getattr(trial_power, "shape", None)
    check(
        "2a the power map has shape (20, 6)",
        power_shape == (20, 6),
        f"expected (20, 6), got {power_shape!r}",
    )
    power_ok = (
        power_shape == (20, 6)
        and np.allclose(np.asarray(trial_power), X.var(axis=2), atol=1e-9)
    )
    check(
        "2b it is the variance over time, not the standard deviation",
        power_ok,
        "the values do not match X.var(axis=2). Power is variance here, "
        "so do not take the square root.",
    )

    # ------------------------------------------------------------ exercise 3
    Xc = None
    centre_error = None
    try:
        Xc = center_over_time(X)
    except Exception as exc:
        centre_error = f"{type(exc).__name__}: {exc}"

    centre_ok = (
        Xc is not None
        and getattr(Xc, "shape", None) == X.shape
        and np.allclose(np.asarray(Xc).mean(axis=2), 0.0, atol=1e-9)
    )
    check(
        "3 every trial and channel is centred over time",
        centre_ok,
        "expected shape (20, 6, 250) with time means of zero. Use "
        "eeg - eeg.mean(axis=2, keepdims=True)."
        + (f" (error: {centre_error})" if centre_error else ""),
    )

    # ------------------------------------------------------------ exercise 4
    Xcar = None
    car_error = None
    try:
        Xcar = apply_car_3d(X)
    except Exception as exc:
        car_error = f"{type(exc).__name__}: {exc}"

    car_ok = (
        Xcar is not None
        and getattr(Xcar, "shape", None) == X.shape
        and np.allclose(np.asarray(Xcar).mean(axis=1), 0.0, atol=1e-9)
    )
    check(
        "4 the common average reference zeroes the channel mean",
        car_ok,
        "expected shape (20, 6, 250) with channel means of zero. Use "
        "eeg - eeg.mean(axis=1, keepdims=True)."
        + (f" (error: {car_error})" if car_error else ""),
    )

    # ------------------------------------------------------------ exercise 5
    flat_shape = getattr(X_flat, "shape", None)
    flat_ok = (
        flat_shape == (20, 1500)
        and np.allclose(np.asarray(X_flat), X.reshape(20, -1), atol=1e-9)
    )
    check(
        "5a the flat table is (20, 1500) and keeps the values",
        flat_ok,
        f"expected (20, 1500) with the same numbers, got {flat_shape!r}",
    )

    four_d_shape = getattr(X_4d, "shape", None)
    four_d_ok = (
        four_d_shape == (20, 1, 6, 250)
        and np.allclose(np.asarray(X_4d).reshape(X.shape), X, atol=1e-9)
    )
    check(
        "5b the 4D tensor is (20, 1, 6, 250) with the same numbers",
        four_d_ok,
        f"expected (20, 1, 6, 250), got {four_d_shape!r}. Use "
        "X[:, np.newaxis, :, :].",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L1.4 complete. Move on to L1.5.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
