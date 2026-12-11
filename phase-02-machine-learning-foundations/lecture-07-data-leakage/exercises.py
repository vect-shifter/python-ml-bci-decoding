"""Exercises for Lecture L2.7: data leakage.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- Exercise 1
# 2000 random columns, random labels. Nothing here can predict anything, so the
# honest score is about 0.50 and every point above that is manufactured.
rng = np.random.default_rng(42)
X_noise = rng.normal(size=(120, 2000))
y_noise = rng.integers(0, 2, size=120)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Part A, leaky: select the 20 columns before cross-validation.
leaky_mean_acc = None  # TODO: float(leaky_scores.mean())

# Part B, clean: put SelectKBest(f_classif, k=20) inside the pipeline.
clean_mean_acc = None  # TODO: float(clean_scores.mean())


# ---------------------------------------------------------------- Exercise 2
def leak_free_cv_score(X, y):
    """Return the mean balanced accuracy of a leak-free pipeline.

    Pipeline: StandardScaler, then LogisticRegression(max_iter=1000, random_state=42)
    CV:       5-fold StratifiedKFold(shuffle=True, random_state=42)
    Scoring:  "balanced_accuracy"
    """
    # TODO: build the pipeline, run cross_val_score, return the mean
    pass


# ---------------------------------------------------------------- Exercise 3
def check_group_folds(X, y, groups, n_splits=4):
    """Return True if no group appears in both halves of any fold."""
    # TODO: iterate over GroupKFold(n_splits=n_splits).split(X, y, groups)
    # and test set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
    pass


# ---------------------------------------------------------------- Exercise 4
def check_temporal_folds(n_samples=100, n_splits=4):
    """Return True if every training index is earlier than every test index."""
    # TODO: iterate over TimeSeriesSplit(n_splits=n_splits).split(np.arange(n_samples))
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

    both_present = leaky_mean_acc is not None and clean_mean_acc is not None
    bias = (leaky_mean_acc - clean_mean_acc) if both_present else None

    check(
        "1a leaky selection beats the clean pipeline",
        bias is not None and bias > 0.15,
        f"expected the leaky score to exceed the clean score by more than 0.15, "
        f"got leaky {leaky_mean_acc!r} and clean {clean_mean_acc!r}",
    )
    check(
        "1b clean score stays near chance",
        clean_mean_acc is not None and 0.35 <= clean_mean_acc <= 0.65,
        f"expected a clean score between 0.35 and 0.65 on pure noise, got "
        f"{clean_mean_acc!r}",
    )

    from sklearn.datasets import load_breast_cancer

    X_bc, y_bc = load_breast_cancer(return_X_y=True)

    score = None
    score_error = None
    try:
        score = leak_free_cv_score(X_bc, y_bc)
    except Exception as exc:
        score_error = f"{type(exc).__name__}: {exc}"

    check(
        "2a helper returns a score above 0.94",
        score is not None and score > 0.94,
        f"expected a balanced accuracy above 0.94, got {score!r}"
        + (f" (error: {score_error})" if score_error else ""),
    )
    check(
        "2b helper returns one number, not a list",
        score is not None and np.isscalar(score),
        f"return the mean of the fold scores, got {type(score).__name__}",
    )

    groups = np.repeat([0, 1, 2, 3], 25)
    group_result = None
    group_error = None
    try:
        group_result = check_group_folds(
            np.zeros((100, 4)), np.zeros(100), groups, n_splits=4
        )
    except Exception as exc:
        group_error = f"{type(exc).__name__}: {exc}"

    check(
        "3 no subject in both halves of a fold",
        group_result is True,
        f"expected True for a disjoint GroupKFold, got {group_result!r}"
        + (f" (error: {group_error})" if group_error else ""),
    )

    time_result = None
    time_error = None
    try:
        time_result = check_temporal_folds(n_samples=100, n_splits=4)
    except Exception as exc:
        time_error = f"{type(exc).__name__}: {exc}"

    check(
        "4 every test index comes after every training index",
        time_result is True,
        f"expected True for TimeSeriesSplit, got {time_result!r}"
        + (f" (error: {time_error})" if time_error else ""),
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.7 complete. Move on to L2.8.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
