"""Exercises for Lecture L2.3: linear and logistic regression.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- Exercise 1
def sigmoid(z):
    """Return 1 / (1 + exp(-z)) for a scalar or a NumPy array."""
    # TODO: use np.exp
    pass


# ---------------------------------------------------------------- Exercise 2
# The data follows y = 3.0 * x + 2.0 exactly.
X_lin = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
y_lin = np.array([2.0, 5.0, 8.0, 11.0, 14.0])

lin_model = None           # TODO: fit LinearRegression()
learned_slope = None       # TODO: float(lin_model.coef_[0])
learned_intercept = None   # TODO: float(lin_model.intercept_)


# ---------------------------------------------------------------- shared data
X_cls, y_cls = make_classification(
    n_samples=300,
    n_features=20,
    n_informative=4,
    n_redundant=2,
    random_state=42,
)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_cls, y_cls, test_size=0.25, random_state=42, stratify=y_cls
)
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)


# ---------------------------------------------------------------- Exercise 3
# Two L2 models: strong regularisation, then weak regularisation.
clf_strong = None  # TODO: C=0.01, random_state=42, fit on (X_tr_sc, y_tr)
clf_weak = None    # TODO: C=100.0, random_state=42, fit on (X_tr_sc, y_tr)


# ---------------------------------------------------------------- Exercise 4
# L1 model: l1_ratio=1.0, solver="liblinear", C=0.1, random_state=42.
clf_l1 = None             # TODO: fit on (X_tr_sc, y_tr)
num_zero_weights = None   # TODO: int(np.sum(clf_l1.coef_ == 0.0))


# ---------------------------------------------------------------- Exercise 5
def predict_with_threshold(model, X_eval, threshold=0.7):
    """Return 1 where P(class 1) >= threshold, else 0, as an int array."""
    # TODO: use model.predict_proba(X_eval)[:, 1]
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

    at_zero = sigmoid(0.0)
    check(
        "1a sigmoid at zero",
        at_zero is not None and abs(at_zero - 0.5) < 1e-6,
        f"expected 0.5, got {at_zero!r}",
    )

    high = sigmoid(10.0)
    low = sigmoid(-10.0)
    extremes_ok = (
        high is not None
        and low is not None
        and abs(high - 1.0) < 1e-4
        and abs(low) < 1e-4
    )
    check(
        "1b sigmoid extremes",
        extremes_ok,
        f"expected about 1 and 0 for +/-10, got {high!r} and {low!r}",
    )

    check(
        "2a learned slope",
        learned_slope is not None and abs(learned_slope - 3.0) < 1e-6,
        f"expected 3.0, got {learned_slope!r}",
    )
    check(
        "2b learned intercept",
        learned_intercept is not None and abs(learned_intercept - 2.0) < 1e-6,
        f"expected 2.0, got {learned_intercept!r}",
    )

    norm_ok = False
    norm_hint = "fit both models first"
    if clf_strong is not None and clf_weak is not None:
        norm_strong = float(np.linalg.norm(clf_strong.coef_))
        norm_weak = float(np.linalg.norm(clf_weak.coef_))
        norm_ok = norm_strong < norm_weak
        norm_hint = (
            f"expected ||w|| at C=0.01 ({norm_strong:.3f}) "
            f"below ||w|| at C=100 ({norm_weak:.3f})"
        )
    check("3 strong regularisation shrinks weights", norm_ok, norm_hint)

    check(
        "4 L1 drives some weights to zero",
        num_zero_weights is not None and num_zero_weights > 0,
        f"expected at least one exact zero weight, got {num_zero_weights!r}",
    )

    threshold_ok = False
    threshold_hint = "fit clf_weak first"
    if clf_weak is not None:
        probs = clf_weak.predict_proba(X_te_sc)[:, 1]
        expected = (probs >= 0.7).astype(int)
        preds = predict_with_threshold(clf_weak, X_te_sc, threshold=0.7)
        threshold_ok = preds is not None and np.array_equal(preds, expected)
        threshold_hint = "the predictions must match (predict_proba >= 0.7)"
    check("5 custom threshold", threshold_ok, threshold_hint)

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.3 complete. Move on to L2.4.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
