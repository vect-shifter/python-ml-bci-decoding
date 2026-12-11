"""Exercises for Lecture L2.8: dimensionality reduction.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_bc, y_bc = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X_bc, y_bc, test_size=0.25, random_state=42, stratify=y_bc
)


# ---------------------------------------------------------------- Exercise 1
# Scale the training rows, fit PCA(n_components=0.95) on them, and read off how
# many components it kept and how much variance they explain.
pca_scaler = None       # TODO: StandardScaler()
X_train_sc = None       # TODO: fit_transform on X_train
pca_95 = None           # TODO: PCA(n_components=0.95), fitted on X_train_sc
n_components_95 = None  # TODO: int(pca_95.n_components_)
total_var_95 = None     # TODO: float(pca_95.explained_variance_ratio_.sum())


# ---------------------------------------------------------------- Exercise 2
# Leak-free PCA pipeline: StandardScaler, PCA(n_components=10),
# LogisticRegression(max_iter=1000, random_state=42).
# Score it on the full dataset with 5-fold stratified CV, balanced accuracy.
pca_pipe = None     # TODO: make_pipeline(...)
pca_cv_mean = None  # TODO: float(mean of cross_val_score)


# ---------------------------------------------------------------- Exercise 3
X_wine, y_wine = load_wine(return_X_y=True)  # 13 features, 3 classes

# Part A: standardise the wine data, then project it to 2 dimensions with
# LinearDiscriminantAnalysis(n_components=2). Shape must be (178, 2).
X_wine_scaled = None  # TODO: StandardScaler().fit_transform(X_wine)
X_wine_lda = None     # TODO: LDA(n_components=2).fit_transform(X_wine_scaled, y_wine)

# Part B: LDA as a classifier inside a pipeline, 5-fold balanced accuracy.
lda_cv_mean = None  # TODO: float(mean of cross_val_score)


# ---------------------------------------------------------------- Exercise 4
# t-SNE is for looking at data, not for feeding a classifier. Project the first
# 60 rows of the breast cancer data to 2 dimensions, standardised first.
X_subset = X_bc[:60]
X_tsne_2d = None  # TODO: TSNE(n_components=2, perplexity=15, random_state=42)


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    scaler_ok = (
        pca_scaler is not None
        and X_train_sc is not None
        and np.allclose(pca_scaler.mean_, X_train.mean(axis=0))
    )
    check(
        "1a PCA sees standardised training rows",
        scaler_ok,
        "fit the scaler on X_train only, then transform it into X_train_sc",
    )

    count_ok = n_components_95 is not None and 8 <= n_components_95 <= 12
    check(
        "1b 95 percent variance in about ten components",
        count_ok,
        f"expected 10 components give or take a couple, got {n_components_95!r}",
    )

    variance_ok = total_var_95 is not None and total_var_95 >= 0.95
    check(
        "1c explained variance reaches 0.95",
        variance_ok,
        f"expected at least 0.95, got {total_var_95!r}",
    )

    pipe_ok = (
        pca_pipe is not None
        and hasattr(pca_pipe, "steps")
        and [name for name, _ in pca_pipe.steps]
        == ["standardscaler", "pca", "logisticregression"]
    )
    check(
        "2a scaler, PCA and model in one pipeline",
        pipe_ok,
        "pca_pipe must be make_pipeline(StandardScaler(), PCA(n_components=10), "
        "LogisticRegression(...))",
    )

    pca_score_ok = pca_cv_mean is not None and pca_cv_mean > 0.94
    check(
        "2b PCA pipeline above 0.94 balanced accuracy",
        pca_score_ok,
        f"expected a cross-validated mean above 0.94, got {pca_cv_mean!r}",
    )

    shape_ok = X_wine_lda is not None and getattr(X_wine_lda, "shape", None) == (178, 2)
    check(
        "3a three classes project to two dimensions",
        shape_ok,
        f"expected shape (178, 2), got "
        f"{None if X_wine_lda is None else getattr(X_wine_lda, 'shape', 'no shape')!r}",
    )

    lda_ok = lda_cv_mean is not None and lda_cv_mean > 0.95
    check(
        "3b LDA classifier above 0.95 balanced accuracy",
        lda_ok,
        f"expected a cross-validated mean above 0.95, got {lda_cv_mean!r}",
    )

    tsne_ok = X_tsne_2d is not None and getattr(X_tsne_2d, "shape", None) == (60, 2)
    check(
        "4 t-SNE embedding has shape (60, 2)",
        tsne_ok,
        f"expected shape (60, 2), got "
        f"{None if X_tsne_2d is None else getattr(X_tsne_2d, 'shape', 'no shape')!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.8 complete. The Phase 2 project is next.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
