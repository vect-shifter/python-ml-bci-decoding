"""Phase 2 project: classification bake-off.

Run:

    python bake_off.py

Complete the four TODO functions below. Then run the grader:

    python check_project.py

The grader imports this file, so keep the function names and signatures.
"""

import json

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42

# One scoring setup for every model, so the table is comparable.
SCORING = {
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "kappa": make_scorer(cohen_kappa_score),
}


def load_data():
    """Return X, y for the bake-off.

    The starter uses the breast cancer dataset: 569 rows, 30 features, 2 classes.
    """
    X, y = load_breast_cancer(return_X_y=True)
    return X, y


def make_splitters():
    """Return (inner_cv, outer_cv).

    inner_cv: 3 folds, shuffled, for tuning inside GridSearchCV
    outer_cv: 5 folds, shuffled, for the score you report
    Both stratified, both with RANDOM_STATE.
    """
    inner_cv = None  # TODO
    outer_cv = None  # TODO
    return inner_cv, outer_cv


def build_models():
    """Return {name: {"pipeline": ..., "param_grid": {...}}} with at least five entries.

    Required:
      - logistic regression, tuning C
      - SVM with RBF kernel, tuning C and gamma
      - random forest, tuning max_depth and min_samples_leaf
      - gradient boosting or LDA
      - a dummy baseline with an empty param_grid

    Every pipeline must contain its own preprocessing. Parameter names inside a
    pipeline use the step__parameter form.
    """
    models = {}

    # TODO: logistic regression
    # models["logistic_regression"] = {
    #     "pipeline": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    #     "param_grid": {"logisticregression__C": [...]},
    # }

    # TODO: SVM with the RBF kernel

    # TODO: random forest, for example
    # models["random_forest"] = {
    #     "pipeline": make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
    #     "param_grid": {"randomforestclassifier__max_depth": [...]},
    # }

    # TODO: gradient boosting or LDA

    # TODO: dummy baseline, for example
    # models["dummy"] = {
    #     "pipeline": make_pipeline(DummyClassifier(strategy="most_frequent")),
    #     "param_grid": {},
    # }

    return models


def evaluate_models(models, X, y):
    """Return {name: {"balanced_accuracy": (mean, std), ...}} for every model.

    For each model:
      1. wrap the pipeline and its grid in GridSearchCV with the inner splitter
      2. score it with cross_validate on the outer splitter
      3. store mean and standard deviation for each metric

    The grid search must be inside cross_validate, not the other way round.
    """
    inner_cv, outer_cv = make_splitters()
    results = {}

    for name, spec in models.items():
        # TODO: grid search, cross_validate, mean and standard deviation
        results[name] = {}

    return results


def print_table(results):
    """Print one row per model. Provided for you."""
    header = (
        f"{'Model':<22} | {'Balanced Acc':>16} | {'ROC-AUC':>16} | {'Kappa':>16}"
    )
    print(header)
    print("-" * len(header))
    for name, metrics in results.items():
        if not metrics:
            print(f"{name:<22} | {'not evaluated yet':>16}")
            continue
        cells = []
        for key in ("balanced_accuracy", "roc_auc", "kappa"):
            mean, std = metrics[key]
            cells.append(f"{mean:.3f} +/- {std:.3f}")
        print(
            f"{name:<22} | {cells[0]:>16} | {cells[1]:>16} | {cells[2]:>16}"
        )


def main():
    X, y = load_data()
    print(f"Rows: {X.shape[0]}, features: {X.shape[1]}")
    print(f"Positive class: {np.mean(y):.1%}")
    print()

    models = build_models()
    if not models:
        print("build_models() returned nothing yet. Fill in the TODOs first.")
        return 1

    results = evaluate_models(models, X, y)
    print_table(results)
    print()

    if all(results.values()):
        with open("bake_off_results.json", "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print("Wrote bake_off_results.json")
        best = max(results, key=lambda name: results[name]["kappa"][0])
        print(f"Highest kappa: {best}")
    else:
        print("Some models were not evaluated. Fill in evaluate_models().")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
