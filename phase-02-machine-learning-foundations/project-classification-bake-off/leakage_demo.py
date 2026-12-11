"""Phase 2 project: leakage demonstration.

Run:

    python leakage_demo.py

The point is to score the same useless data twice. The leaky version selects
features before cross-validation, so the selection sees the rows it will be
tested on. The clean version moves the selection inside the pipeline.

True accuracy on noise is 0.50. Anything above that is manufactured.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def make_noise(n_rows=120, n_columns=2000, seed=RANDOM_STATE):
    """Return X, y with no signal at all. Any score above 0.50 is leakage."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_columns))
    y = rng.integers(0, 2, size=n_rows)
    return X, y


def leaky_cv_mean(X=None, y=None):
    """Select 20 columns on ALL rows, then cross-validate. This is the bug."""
    if X is None or y is None:
        X, y = make_noise()

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    # TODO: X_selected = SelectKBest(f_classif, k=20).fit_transform(X, y)
    X_selected = None  # TODO

    # TODO: score make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # on X_selected with cross_val_score, and return the mean as a float
    return None


def clean_cv_mean(X=None, y=None):
    """Select inside the pipeline, so each fold selects on its own training rows."""
    if X is None or y is None:
        X, y = make_noise()

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    # TODO: build the pipeline with SelectKBest as the first step,
    # cross-validate on the full X, and return the mean as a float
    return None


def main():
    leaky = leaky_cv_mean()
    clean = clean_cv_mean()

    print("Experiment: 2000 random columns, random labels")
    print("True accuracy by construction: 0.500")
    print()

    if leaky is None or clean is None:
        print("Finish the two functions in this file first.")
        return 1

    print(f"Leaky, selection before cross-validation: {leaky:.3f}")
    print(f"Clean, selection inside the pipeline:     {clean:.3f}")
    print(f"Artificial inflation:                    +{(leaky - clean) * 100:.1f} pp")
    print()
    print("The leaky number is not a skill. It is rows from the test folds")
    print("telling the selector which columns match their labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
