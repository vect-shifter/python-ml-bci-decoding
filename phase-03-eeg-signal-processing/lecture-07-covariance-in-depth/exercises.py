"""Exercises for Lecture L3.7: covariance in depth.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going, so one run shows
everything that still needs work. It needs numpy, scikit-learn and pyriemann,
all three in requirements.txt.
"""

import numpy as np
from pyriemann.estimation import Covariances
from sklearn.covariance import LedoitWolf


# ---------------------------------------------------------------- Exercise 1
def is_spd(mat, tol=1e-10):
    """Return True when ``mat`` is symmetric positive definite.

    SPD means all four of these hold:

    - ``mat`` is a 2D square matrix;
    - it is symmetric: ``np.allclose(mat, mat.T, atol=1e-8)``;
    - every eigenvalue is strictly greater than ``tol``, computed with
      ``np.linalg.eigvalsh`` so the result is real and sorted ascending;
    - so it is invertible and a matrix logarithm exists.

    Return a Python ``bool``, not a numpy boolean.
    """
    # TODO: square check, symmetry check, eigenvalue check
    pass


# ---------------------------------------------------------------- Exercise 2
def apply_car(trial):
    """Apply a common average reference to one (n_channels, n_times) trial.

    Subtract the mean across channels at every time point
    (``axis=0, keepdims=True``) and return the result with the same shape.
    """
    # TODO: one subtraction
    pass


# ---------------------------------------------------------------- Exercise 3
def shrinkage_cov_single(trial):
    """Return the Ledoit-Wolf covariance of one (n_channels, n_times) trial.

    ``LedoitWolf`` expects ``(n_samples, n_features)``, which is
    ``(n_times, n_channels)``, so fit it on ``trial.T`` and return
    ``.covariance_`` of shape ``(n_channels, n_channels)``.
    """
    # TODO: fit on the transpose, return the covariance
    pass


# ---------------------------------------------------------------- Exercise 4
def shrinkage_cov_batch(X):
    """Return (n_trials, n_channels, n_channels) Ledoit-Wolf covariances.

    ``X`` is a 3D tensor of shape ``(n_trials, n_channels, n_times)``. PyRiemann
    takes the whole tensor and does the loop for you:

        Covariances(estimator="lwf").transform(X)

    Every returned matrix is symmetric positive definite by construction.
    """
    # TODO: one PyRiemann transform call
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
    eye_result = None
    non_symmetric_result = None
    singular_result = None
    spd_error = None
    try:
        eye_result = is_spd(np.eye(4))
        non_symmetric_result = is_spd(np.array([[1.0, 2.0], [0.0, 1.0]]))
        singular_result = is_spd(np.array([[1.0, 1.0], [1.0, 1.0]]))
    except Exception as exc:
        spd_error = f"{type(exc).__name__}: {exc}"

    spd_error_note = f" (error: {spd_error})" if spd_error else ""

    check(
        "1a the identity matrix is SPD",
        eye_result is True,
        "is_spd(np.eye(4)) should return True. Eigenvalues are all 1, so the "
        "tol comparison passes; make sure you return a Python bool, because a "
        "numpy bool is not the object True." + spd_error_note,
    )

    check(
        "1b a non-symmetric matrix is not SPD",
        non_symmetric_result is False,
        "the matrix [[1, 2], [0, 1]] has positive eigenvalues but is not "
        "symmetric, so it is not SPD. Compare mat with mat.T." + spd_error_note,
    )

    check(
        "1c a singular matrix is not SPD",
        singular_result is False,
        "[[1, 1], [1, 1]] has eigenvalues 2 and 0, so the smallest one fails "
        "the strict 'greater than tol' test." + spd_error_note,
    )

    # ------------------------------------------------------------ exercise 2
    rng = np.random.default_rng(42)
    trial = rng.normal(0.0, 10.0, size=(8, 250))

    trial_car = None
    car_error = None
    try:
        trial_car = apply_car(trial)
    except Exception as exc:
        car_error = f"{type(exc).__name__}: {exc}"

    check(
        "2a CAR keeps the (n_channels, n_times) shape",
        trial_car is not None and np.shape(trial_car) == (8, 250),
        f"expected shape (8, 250), got {np.shape(trial_car)}"
        + (f" (error: {car_error})" if car_error else ""),
    )

    raw_cov = None
    min_eig_raw = None
    car_cov_error = None
    raw_cov_is_spd = None
    if trial_car is not None and np.shape(trial_car) == (8, 250):
        try:
            raw_cov = np.cov(trial_car)
            min_eig_raw = float(np.min(np.linalg.eigvalsh(raw_cov)))
            raw_cov_is_spd = is_spd(raw_cov)
        except Exception as exc:
            car_cov_error = f"{type(exc).__name__}: {exc}"

    car_cov_singular = (
        raw_cov is not None
        and raw_cov_is_spd is False
        and min_eig_raw is not None
        and min_eig_raw <= 1e-10
    )
    check(
        "2b the CAR covariance is singular",
        car_cov_singular,
        "subtracting the channel mean forces the rows of the trial to sum to "
        "zero, so the sample covariance has one eigenvalue at about 1e-16. "
        "Expected is_spd(...) to be False and the smallest eigenvalue <= 1e-10."
        + (f" (error: {car_cov_error})" if car_cov_error else ""),
    )

    # ------------------------------------------------------------ exercise 3
    cov_lw = None
    lw_error = None
    if trial_car is not None and np.shape(trial_car) == (8, 250):
        try:
            cov_lw = shrinkage_cov_single(trial_car)
        except Exception as exc:
            lw_error = f"{type(exc).__name__}: {exc}"

    check(
        "3a the shrinkage covariance has shape (C, C)",
        cov_lw is not None and np.shape(cov_lw) == (8, 8),
        f"expected shape (8, 8), got {np.shape(cov_lw)}. LedoitWolf is fitted "
        "on trial.T, so .covariance_ is (n_channels, n_channels)."
        + (f" (error: {lw_error})" if lw_error else ""),
    )

    min_eig_lw = None
    lw_is_spd = None
    lw_check_error = None
    if cov_lw is not None and np.shape(cov_lw) == (8, 8):
        try:
            min_eig_lw = float(np.min(np.linalg.eigvalsh(cov_lw)))
            lw_is_spd = is_spd(cov_lw)
        except Exception as exc:
            lw_check_error = f"{type(exc).__name__}: {exc}"

    shrinkage_fixes_it = (
        lw_is_spd is True
        and min_eig_lw is not None
        and min_eig_lw > 0.1
    )
    check(
        "3b shrinkage lifts every eigenvalue above 0.1",
        shrinkage_fixes_it,
        "Ledoit-Wolf pulls the matrix toward a scaled identity, so every "
        "eigenvalue becomes (1 - alpha) * eigenvalue + alpha * mu and stays "
        "strictly positive."
        + (f" (error: {lw_check_error})" if lw_check_error else ""),
    )

    # ------------------------------------------------------------ exercise 4
    x_batch = None
    batch_error = None
    try:
        x_batch = np.array(
            [apply_car(rng.normal(0.0, 10.0, size=(8, 250))) for _ in range(12)]
        )
    except Exception as exc:
        batch_error = f"{type(exc).__name__}: {exc}"

    covs_batch = None
    covs_error = None
    if x_batch is not None and np.shape(x_batch) == (12, 8, 250):
        try:
            covs_batch = shrinkage_cov_batch(x_batch)
        except Exception as exc:
            covs_error = f"{type(exc).__name__}: {exc}"

    check(
        "4a the batch covariance tensor has shape (n_trials, C, C)",
        covs_batch is not None and np.shape(covs_batch) == (12, 8, 8),
        f"expected shape (12, 8, 8), got {np.shape(covs_batch)}. "
        "Covariances(estimator='lwf').transform(X) keeps the trial axis and "
        "replaces the two time axes with two channel axes."
        + (f" (error: {covs_error})" if covs_error else "")
        + (f" (error: {batch_error})" if batch_error else ""),
    )

    all_spd = False
    batch_spd_error = None
    if covs_batch is not None and np.shape(covs_batch) == (12, 8, 8):
        try:
            all_spd = all(is_spd(mat) for mat in covs_batch)
        except Exception as exc:
            batch_spd_error = f"{type(exc).__name__}: {exc}"

    check(
        "4b every matrix in the batch is SPD",
        all_spd,
        "one of the twelve matrices failed the SPD test. With shrinkage every "
        "matrix should pass; if a few fail, check that the estimator is 'lwf' "
        "and not the plain sample covariance 'scm'."
        + (f" (error: {batch_spd_error})" if batch_spd_error else ""),
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.7 complete. Phase 3 project next.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
