"""Exercises for Lecture L2.6: pipelines and tuning.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)


# ---------------------------------------------------------------- Exercise 1
# Leak-free pipeline plus 5-fold stratified cross-validation.
#   pipe:    StandardScaler, then LogisticRegression(max_iter=1000, random_state=42)
#   cv:      StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#   scoring: "balanced_accuracy"
lr_pipe = None    # TODO: make_pipeline(...)
lr_scores = None  # TODO: cross_val_score(...)


# ---------------------------------------------------------------- Exercise 2
df_mixed = pd.DataFrame(
    {
        "age": [21, 25, 30, 22, 28, 35],
        "snr": [12.5, 9.0, 15.2, 11.1, 14.0, 8.5],
        "headset": ["gel", "dry", "gel", "dry", "gel", "dry"],
    }
)
y_mixed = np.array([1, 0, 1, 0, 1, 0])

# Scale the two numeric columns and one-hot encode the text column, in one
# ColumnTransformer. The transformed output must have shape (6, 4).
preprocessor = None    # TODO: ColumnTransformer(...)
X_transformed = None   # TODO: fit_transform on df_mixed


# ---------------------------------------------------------------- Exercise 3
svm_pipe = None  # TODO: make_pipeline(StandardScaler(), SVC(random_state=42))
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
param_grid = {"svc__C": [0.1, 1.0, 10.0], "svc__gamma": ["scale", 0.01]}
grid = None      # TODO: GridSearchCV(svm_pipe, param_grid, cv=inner_cv, ...), fitted


# ---------------------------------------------------------------- Exercise 4
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
nested_scores = None  # TODO: cross_val_score over a fresh GridSearchCV


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    pipe_ok = (
        lr_pipe is not None
        and hasattr(lr_pipe, "steps")
        and [name for name, _ in lr_pipe.steps] == ["standardscaler", "logisticregression"]
    )
    check(
        "1a scaler and model in one pipeline",
        pipe_ok,
        "lr_pipe must be make_pipeline(StandardScaler(), LogisticRegression(...))",
    )

    scores_ok = (
        lr_scores is not None
        and len(lr_scores) == 5
        and np.mean(lr_scores) > 0.94
    )
    check(
        "1b five folds above 0.94 balanced accuracy",
        scores_ok,
        f"expected 5 scores with mean above 0.94, got "
        f"{None if lr_scores is None else list(np.round(lr_scores, 4))!r}",
    )

    shape_ok = (
        preprocessor is not None
        and X_transformed is not None
        and getattr(X_transformed, "shape", None) == (6, 4)
    )
    check(
        "2a two numeric columns plus two one-hot columns",
        shape_ok,
        f"expected shape (6, 4), got "
        f"{None if X_transformed is None else getattr(X_transformed, 'shape', 'no shape')!r}",
    )

    grid_ok = grid is not None and hasattr(grid, "best_params_")
    check(
        "3a grid search fitted",
        grid_ok,
        "fit the GridSearchCV object, not just the pipeline",
    )

    params_ok = (
        grid_ok
        and "svc__C" in grid.best_params_
        and "svc__gamma" in grid.best_params_
    )
    check(
        "3b double underscore names both parameters",
        params_ok,
        f"expected svc__C and svc__gamma in best_params_, got "
        f"{None if not grid_ok else grid.best_params_!r}",
    )

    best_ok = grid_ok and grid.best_score_ > 0.94
    check(
        "3c best inner score above 0.94",
        best_ok,
        f"expected best_score_ above 0.94, got "
        f"{None if not grid_ok else round(float(grid.best_score_), 4)!r}",
    )

    nested_ok = nested_scores is not None and len(nested_scores) == 5
    check(
        "4a five outer folds",
        nested_ok,
        f"expected 5 outer scores, got "
        f"{None if nested_scores is None else len(nested_scores)!r}",
    )

    nested_mean_ok = nested_ok and np.mean(nested_scores) > 0.94
    check(
        "4b nested score above 0.94",
        nested_mean_ok,
        f"expected a nested mean above 0.94, got "
        f"{None if not nested_ok else round(float(np.mean(nested_scores)), 4)!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.6 complete. Move on to L2.7.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
