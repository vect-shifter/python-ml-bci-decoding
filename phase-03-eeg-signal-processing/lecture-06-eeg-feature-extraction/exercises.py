"""Exercises for Lecture L3.6: EEG feature extraction.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going, so one run shows
everything that still needs work. It needs numpy and scipy.
"""

import numpy as np
from scipy.signal import welch


# ---------------------------------------------------------------- Exercise 1
def extract_log_band_power(X, sfreq, bands=((8.0, 12.0), (13.0, 30.0))):
    """Return log-band power features of shape (n_trials, n_channels * n_bands).

    X has shape (n_trials, n_channels, n_times). For every trial and channel,
    compute the Welch PSD along the time axis:

        freqs, psd = welch(X, fs=sfreq, nperseg=int(sfreq * 2), axis=-1)

    For each (fmin, fmax) pair in ``bands``, keep the frequency bins inside the
    band, integrate the PSD with ``np.trapezoid(..., freqs[mask], axis=-1)``,
    then take ``np.log(power + 1e-12)``. Concatenate the bands along axis 1, so
    the result is (n_trials, n_channels * len(bands)).
    """
    # TODO: Welch, band masks, integrate, log, concatenate along axis 1
    pass


# ---------------------------------------------------------------- Exercise 2
def hjorth_parameters(x):
    """Return (activity, mobility, complexity) for a 1D channel signal ``x``.

    dx and ddx are the first and second differences:

        activity   = np.var(x)
        mobility   = np.sqrt(np.var(dx) / np.var(x))
        complexity = np.sqrt(np.var(ddx) / np.var(dx)) / mobility

    Return three Python floats.
    """
    # TODO: first and second differences, then the three parameters
    pass


# ---------------------------------------------------------------- Exercise 3
def compute_trial_covariances(X):
    """Return the (n_trials, n_channels, n_channels) covariance tensor.

    X has shape (n_trials, n_channels, n_times). For each trial, ``np.cov(trial)``
    gives the (n_channels, n_channels) spatial covariance matrix. Stack the
    matrices along a new first axis.
    """
    # TODO: one (n_channels, n_channels) matrix per trial
    pass


# ---------------------------------------------------------------- Exercise 4
def class_covariance_contrast(covs, y, class_a=0, class_b=1):
    """Return (mean_a, mean_b, mean_a - mean_b) from a covariance tensor.

    ``covs`` has shape (n_trials, n_channels, n_channels) and ``y`` the class
    label of every trial. The two means are averaged over the trials of one class
    only, so each is still (n_channels, n_channels).
    """
    # TODO: mean covariance per class, then the contrast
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

    sfreq = 250.0
    n_times = int(3.0 * sfreq)
    t = np.arange(n_times) / sfreq
    rng = np.random.default_rng(42)

    x_syn = rng.normal(0.0, 5.0, size=(20, 4, n_times))
    x_syn[:, 1, :] += 15.0 * np.sin(2 * np.pi * 10.0 * t)  # strong mu on channel 1

    # ------------------------------------------------------------ exercise 1
    feats = None
    feats_error = None
    try:
        feats = extract_log_band_power(x_syn, sfreq, bands=((8.0, 12.0), (13.0, 30.0)))
    except Exception as exc:
        feats_error = f"{type(exc).__name__}: {exc}"

    check(
        "1a log-band power has shape (n_trials, n_channels * n_bands)",
        feats is not None and np.shape(feats) == (20, 8),
        f"expected shape (20, 8) for 4 channels and 2 bands, got {np.shape(feats)}"
        + (f" (error: {feats_error})" if feats_error else ""),
    )

    check(
        "1b every feature is finite",
        feats is not None and np.all(np.isfinite(feats)),
        "a -inf or nan came back. Raw power can be zero, and log(0) is -inf, so "
        "add 1e-12 inside the log.",
    )

    # ------------------------------------------------------------ exercise 2
    sig_10 = np.sin(2 * np.pi * 10.0 * t)
    sig_20 = np.sin(2 * np.pi * 20.0 * t)
    h10 = None
    h20 = None
    hjorth_error = None
    try:
        h10 = hjorth_parameters(sig_10)
        h20 = hjorth_parameters(sig_20)
    except Exception as exc:
        hjorth_error = f"{type(exc).__name__}: {exc}"

    check(
        "2a Hjorth returns three numbers",
        h10 is not None
        and h20 is not None
        and np.shape(h10) == (3,)
        and np.shape(h20) == (3,),
        f"expected two 3-tuples, got {h10!r} and {h20!r}"
        + (f" (error: {hjorth_error})" if hjorth_error else ""),
    )

    mobility_doubles = (
        h10 is not None
        and h20 is not None
        and np.shape(h10) == (3,)
        and np.shape(h20) == (3,)
        and h20[1] > 1.8 * h10[1]
    )
    check(
        "2b the 20 Hz tone has about twice the mobility of the 10 Hz tone",
        mobility_doubles,
        f"mobility should double when the frequency doubles; got {h10!r} for "
        f"10 Hz and {h20!r} for 20 Hz. Check that mobile is sqrt(var(dx)/var(x)).",
    )

    # ------------------------------------------------------------ exercise 3
    covs = None
    covs_error = None
    try:
        covs = compute_trial_covariances(x_syn)
    except Exception as exc:
        covs_error = f"{type(exc).__name__}: {exc}"

    check(
        "3a the covariance tensor has shape (n_trials, C, C)",
        covs is not None and np.shape(covs) == (20, 4, 4),
        f"expected shape (20, 4, 4), got {np.shape(covs)}"
        + (f" (error: {covs_error})" if covs_error else ""),
    )

    symmetric = (
        covs is not None
        and np.shape(covs) == (20, 4, 4)
        and np.allclose(covs[0], covs[0].T)
    )
    check(
        "3b the first covariance matrix is symmetric",
        symmetric,
        "cov[0, 0] is not equal to cov[0].T. A spatial covariance is symmetric "
        "by construction, so a transpose is in the wrong place.",
    )

    # ------------------------------------------------------------ exercise 4
    y = np.array([0] * 10 + [1] * 10)
    x_cls = rng.normal(0.0, 3.0, size=(20, 4, n_times))
    x_cls[:10, 1, :] += 15.0 * np.sin(2 * np.pi * 10.0 * t)   # class 0: high ch 1
    x_cls[10:, 2, :] += 15.0 * np.sin(2 * np.pi * 10.0 * t)   # class 1: high ch 2

    covs_cls = None
    res = None
    contrast_error = None
    try:
        covs_cls = compute_trial_covariances(x_cls)
        res = class_covariance_contrast(covs_cls, y, class_a=0, class_b=1)
    except Exception as exc:
        contrast_error = f"{type(exc).__name__}: {exc}"

    three_matrices = (
        res is not None
        and len(res) == 3
        and all(np.shape(mat) == (4, 4) for mat in res)
    )
    check(
        "4a the contrast returns three (C, C) matrices",
        three_matrices,
        f"expected (mean_a, mean_b, mean_a - mean_b), got {res!r}"
        + (f" (error: {contrast_error})" if contrast_error else ""),
    )

    diff = res[2] if three_matrices else None
    opposite_signs = diff is not None and diff[1, 1] > 50.0 and diff[2, 2] < -50.0
    check(
        "4b the contrast is positive on channel 1 and negative on channel 2",
        opposite_signs,
        "channel 1 carries the rhythm in class 0 and channel 2 carries it in "
        "class 1, so the difference of the class means should be positive at "
        "[1, 1] and negative at [2, 2]. Check that the means use the labels y.",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.6 complete. Move on to L3.7.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
