"""Exercises for Lecture L2.2: the scikit-learn pattern.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)


# ---------------------------------------------------------------- Exercise 1
# 80/20 split, seed 42, stratified. Expected sizes: 455 train, 114 test.
X_train, X_test, y_train, y_test = (None, None, None, None)  # TODO


# ---------------------------------------------------------------- Exercise 2
# Fit the scaler on the training rows only.
scaler = None      # TODO: StandardScaler()
X_train_sc = None  # TODO: fit_transform on X_train
X_test_sc = None   # TODO: transform X_test


# ---------------------------------------------------------------- Exercise 3
# Logistic regression, then predictions and test accuracy.
clf = None        # TODO: LogisticRegression(max_iter=1000, random_state=42)
y_pred = None     # TODO: fit on the scaled training rows, predict on the test rows
test_acc = None   # TODO: accuracy_score(y_test, y_pred)


# ---------------------------------------------------------------- Exercise 4
def evaluate_models(models_dict, X_tr, y_tr, X_te, y_te):
    """Fit every model and return {name: {"train_acc": float, "test_acc": float}}."""
    results = {}
    # TODO: loop over models_dict.items(), fit, predict on train and test
    return results


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    split_ok = (
        X_train is not None
        and X_test is not None
        and len(X_train) == 455
        and len(X_test) == 114
    )
    check(
        "1 stratified 80/20 split",
        split_ok,
        f"expected 455 and 114 rows, got "
        f"{None if X_train is None else len(X_train)} and "
        f"{None if X_test is None else len(X_test)}",
    )

    check(
        "2a scaler fitted on train only",
        scaler is not None
        and X_train_sc is not None
        and np.allclose(scaler.mean_, X_train.mean(axis=0)),
        "scaler.mean_ must match X_train.mean(axis=0), not the full X",
    )
    check(
        "2b scaled training mean is zero",
        X_train_sc is not None
        and np.allclose(X_train_sc.mean(axis=0), 0.0, atol=1e-7),
        "after scaling, each column of X_train_sc should have mean 0",
    )

    check(
        "3 logistic regression accuracy",
        clf is not None
        and y_pred is not None
        and test_acc is not None
        and test_acc > 0.90,
        f"expected test accuracy above 0.90, got {test_acc!r}",
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=50, random_state=42),
        "SVM": SVC(kernel="rbf", random_state=42),
    }

    table = None
    table_error = None
    if X_train_sc is not None and X_test_sc is not None:
        try:
            table = evaluate_models(models, X_train_sc, y_train, X_test_sc, y_test)
        except Exception as exc:
            table_error = f"{type(exc).__name__}: {exc}"

    keys_ok = isinstance(table, dict) and set(table.keys()) == set(models.keys())
    check(
        "4a one result per model",
        keys_ok,
        f"expected keys {sorted(models)}, got {table!r}"
        + (f" (error: {table_error})" if table_error else ""),
    )

    structure_ok = keys_ok and all(
        isinstance(metrics, dict)
        and "train_acc" in metrics
        and "test_acc" in metrics
        for metrics in table.values()
    )
    check(
        "4b train and test accuracy stored",
        structure_ok,
        f"every value needs train_acc and test_acc, got {table!r}",
    )

    accuracy_ok = (
        structure_ok
        and all(metrics["test_acc"] > 0.90 for metrics in table.values())
    )
    check(
        "4c every model above 0.90 on test",
        accuracy_ok,
        f"expected test accuracy above 0.90 for all models, got {table!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.2 complete. Move on to L2.3.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
