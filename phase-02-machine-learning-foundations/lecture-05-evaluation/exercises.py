"""Exercises for Lecture L2.5: evaluation.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- Exercise 1
# A model that predicts class 0 for every row: 90 zeros and 10 ones.
y_true_imb = np.array([0] * 90 + [1] * 10)
y_pred_dummy = np.zeros(100, dtype=int)

dummy_acc = None      # TODO: accuracy_score(...)
dummy_bal_acc = None  # TODO: balanced_accuracy_score(...)
dummy_kappa = None    # TODO: cohen_kappa_score(...)


# ---------------------------------------------------------------- Exercise 2
def compute_metrics(y_true, y_pred, y_prob):
    """Return {"accuracy", "balanced_accuracy", "roc_auc", "kappa"} as floats.

    y_prob is P(class 1), one number per row, not the hard 0 or 1 prediction.
    """
    # TODO: use the four sklearn metrics imported above
    pass


# ---------------------------------------------------------------- Exercise 3
def logo_evaluate(X, y, groups):
    """Leave-one-group-out cross-validation, returning one score per group.

    Inside every fold:
      1. fit StandardScaler on the training rows of that fold only
      2. transform the training and test rows with it
      3. fit LogisticRegression(max_iter=1000, random_state=42)
      4. append balanced_accuracy_score on the held out group
    """
    logo = LeaveOneGroupOut()
    fold_scores = []
    # TODO: loop over logo.split(X, y, groups=groups)
    return fold_scores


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
        "1a accuracy hides the problem",
        dummy_acc is not None and abs(dummy_acc - 0.90) < 1e-6,
        f"expected 0.90, got {dummy_acc!r}",
    )
    check(
        "1b balanced accuracy exposes it",
        dummy_bal_acc is not None and abs(dummy_bal_acc - 0.50) < 1e-6,
        f"expected 0.50, got {dummy_bal_acc!r}",
    )
    check(
        "1c kappa is zero for a useless model",
        dummy_kappa is not None and abs(dummy_kappa) < 1e-6,
        f"expected 0.00, got {dummy_kappa!r}",
    )

    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.10, 0.20, 0.30, 0.60, 0.80, 0.90])

    metrics = None
    metrics_error = None
    try:
        metrics = compute_metrics(y_true, y_pred, y_prob)
    except Exception as exc:
        metrics_error = f"{type(exc).__name__}: {exc}"

    keys_ok = isinstance(metrics, dict) and set(metrics.keys()) == {
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "kappa",
    }
    check(
        "2a four metric keys",
        keys_ok,
        f"expected accuracy, balanced_accuracy, roc_auc, kappa, got {metrics!r}"
        + (f" (error: {metrics_error})" if metrics_error else ""),
    )

    auc_ok = isinstance(metrics, dict) and abs(metrics.get("roc_auc", -1) - 1.0) < 1e-6
    check(
        "2b AUC uses the probabilities",
        auc_ok,
        f"expected roc_auc 1.0, got {None if not isinstance(metrics, dict) else metrics.get('roc_auc')!r}",
    )

    balanced_ok = (
        isinstance(metrics, dict)
        and abs(metrics.get("balanced_accuracy", -1) - 0.875) < 1e-6
    )
    check(
        "2c balanced accuracy 0.875",
        balanced_ok,
        f"expected balanced_accuracy 0.875, got "
        f"{None if not isinstance(metrics, dict) else metrics.get('balanced_accuracy')!r}",
    )

    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=5, random_state=42
    )
    groups = np.repeat([0, 1, 2, 3], 50)

    scores = []
    logo_error = None
    try:
        scores = logo_evaluate(X, y, groups)
    except Exception as exc:
        logo_error = f"{type(exc).__name__}: {exc}"

    count_ok = len(scores) == 4
    check(
        "3a one fold per group",
        count_ok,
        f"expected 4 scores, got {len(scores)}"
        + (f" (error: {logo_error})" if logo_error else ""),
    )

    range_ok = count_ok and all(0.5 < score <= 1.0 for score in scores)
    check(
        "3b every fold score is sane",
        range_ok,
        f"expected every score in (0.5, 1.0], got {scores!r}",
    )

    mean_ok = count_ok and np.mean(scores) > 0.65
    check(
        "3c mean balanced accuracy above 0.65",
        mean_ok,
        f"expected a mean above 0.65, got "
        f"{np.mean(scores) if count_ok else None!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.5 complete. Move on to L2.6.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
