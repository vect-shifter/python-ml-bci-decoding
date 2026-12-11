"""Exercises for Lecture L2.4: trees, ensembles and SVM.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from sklearn.datasets import make_classification, make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- shared data
X, y = make_classification(
    n_samples=400,
    n_features=15,
    n_informative=5,
    n_redundant=3,
    flip_y=0.10,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# ---------------------------------------------------------------- Exercise 1
def depth_sweep(X_tr, y_tr, X_te, y_te, depths):
    """Fit one tree per depth and return (train_accs, test_accs).

    Each tree is DecisionTreeClassifier(max_depth=d, random_state=42).
    """
    train_accs = []
    test_accs = []
    # TODO: loop over depths, fit, then append train and test scores
    return train_accs, test_accs


# ---------------------------------------------------------------- Exercise 2
# An unconstrained tree memorises the training set. A random forest, which
# averages 100 trees, generalises better on the same split.
deep_tree = None  # TODO: DecisionTreeClassifier(max_depth=None, random_state=42), fitted
rf_model = None   # TODO: RandomForestClassifier(n_estimators=100, random_state=42), fitted


# ---------------------------------------------------------------- Exercise 3
# Shallow boosted trees: n_estimators=100, learning_rate=0.1, max_depth=3.
gb_model = None  # TODO: GradientBoostingClassifier(...), fitted


# ---------------------------------------------------------------- Exercise 4
X_m, y_m = make_moons(n_samples=400, noise=0.2, random_state=42)
Xm_train, Xm_test, ym_train, ym_test = train_test_split(
    X_m, y_m, test_size=0.3, random_state=42, stratify=y_m
)

# The moons data is not linearly separable, so the linear kernel has to lose.
# Scale with the training rows only, then fit both kernels.
moon_scaler = None  # TODO: StandardScaler()
Xm_train_sc = None  # TODO: fit_transform on Xm_train
Xm_test_sc = None   # TODO: transform on Xm_test
svm_linear = None   # TODO: SVC(kernel="linear", random_state=42), fitted
svm_rbf = None      # TODO: SVC(kernel="rbf", random_state=42), fitted


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    depths = [1, 3, 5, 10, 15]
    train_accs, test_accs = [], []
    sweep_error = None
    try:
        train_accs, test_accs = depth_sweep(
            X_train, y_train, X_test, y_test, depths
        )
    except Exception as exc:
        sweep_error = f"{type(exc).__name__}: {exc}"

    lengths_ok = len(train_accs) == len(depths) and len(test_accs) == len(depths)
    check(
        "1a one score per depth",
        lengths_ok,
        f"expected {len(depths)} scores in each list, got "
        f"{len(train_accs)} and {len(test_accs)}"
        + (f" (error: {sweep_error})" if sweep_error else ""),
    )

    grows_ok = (
        lengths_ok
        and len(train_accs) > 0
        and train_accs[-1] > train_accs[0]
        and train_accs[-1] >= 0.98
    )
    check(
        "1b deep tree memorises the training set",
        grows_ok,
        f"expected the depth 15 train score above the depth 1 score and near "
        f"1.00, got {train_accs!r}",
    )

    tree_test, rf_test = None, None
    if deep_tree is not None:
        tree_test = deep_tree.score(X_test, y_test)
    if rf_model is not None:
        rf_test = rf_model.score(X_test, y_test)

    check(
        "2a both models fitted",
        deep_tree is not None and rf_model is not None,
        "fit deep_tree and rf_model on X_train and y_train",
    )
    check(
        "2b random forest beats the deep tree on test",
        tree_test is not None and rf_test is not None and rf_test > tree_test,
        f"expected RF test accuracy above the deep tree, got "
        f"tree {tree_test!r} and RF {rf_test!r}",
    )

    gb_test = None if gb_model is None else gb_model.score(X_test, y_test)
    check(
        "3 gradient boosting above 0.75 on test",
        gb_test is not None and gb_test > 0.75,
        f"expected test accuracy above 0.75, got {gb_test!r}",
    )

    scaler_ok = (
        moon_scaler is not None
        and Xm_train_sc is not None
        and np.allclose(moon_scaler.mean_, Xm_train.mean(axis=0))
    )
    check(
        "4a scaler fitted on the training rows only",
        scaler_ok,
        "moon_scaler.mean_ must match Xm_train.mean(axis=0), not the full moons data",
    )

    lin_acc, rbf_acc = None, None
    if svm_linear is not None and Xm_test_sc is not None:
        lin_acc = svm_linear.score(Xm_test_sc, ym_test)
    if svm_rbf is not None and Xm_test_sc is not None:
        rbf_acc = svm_rbf.score(Xm_test_sc, ym_test)

    check(
        "4b RBF kernel clearly beats the linear kernel",
        lin_acc is not None
        and rbf_acc is not None
        and rbf_acc > lin_acc + 0.05,
        f"expected RBF test accuracy at least 0.05 above linear, got "
        f"linear {lin_acc!r} and RBF {rbf_acc!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.4 complete. Move on to L2.5.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
