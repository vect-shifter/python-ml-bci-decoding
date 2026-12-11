"""PCA explained variance, a leak-free PCA pipeline, and a supervised LDA projection."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

X_bc, y_bc = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X_bc, y_bc, test_size=0.25, random_state=42, stratify=y_bc
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

pca = PCA().fit(X_train_sc)
cumulative = np.cumsum(pca.explained_variance_ratio_)

print(f"Breast cancer data: {X_bc.shape[0]} rows, {X_bc.shape[1]} features")
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
print()
print("Variance explained by the first k components:")
for k in (1, 2, 5, 10, 15, 20):
    print(f"  k={k:<3} cumulative {cumulative[k - 1]:.3f}")

n_95 = int(np.searchsorted(cumulative, 0.95) + 1)
print()
print(f"Components needed for 95 percent variance: {n_95} of {X_bc.shape[1]}")
print()

pca_10 = make_pipeline(
    StandardScaler(),
    PCA(n_components=10),
    LogisticRegression(max_iter=1000, random_state=42),
)
pca_10_scores = cross_val_score(pca_10, X_bc, y_bc, cv=cv, scoring="balanced_accuracy")

plain = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
)
plain_scores = cross_val_score(plain, X_bc, y_bc, cv=cv, scoring="balanced_accuracy")

print("5-fold balanced accuracy on the full dataset:")
print(f"  scaler + logistic regression, all 30 features: {plain_scores.mean():.4f}")
print(f"  scaler + PCA(10) + logistic regression:        {pca_10_scores.mean():.4f}")
print()

X_wine, y_wine = load_wine(return_X_y=True)
wine_scaler = StandardScaler().fit(X_wine)
X_wine_sc = wine_scaler.transform(X_wine)
X_wine_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X_wine_sc, y_wine)

lda_pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
lda_scores = cross_val_score(lda_pipe, X_wine, y_wine, cv=cv, scoring="balanced_accuracy")
lr_scores = cross_val_score(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    X_wine,
    y_wine,
    cv=cv,
    scoring="balanced_accuracy",
)

print(f"Wine data: {X_wine.shape[0]} rows, {X_wine.shape[1]} features, 3 classes")
print(f"  LDA projection shape: {X_wine_lda.shape}")
print(f"  LDA 5-fold balanced accuracy:              {lda_scores.mean():.4f}")
print(f"  logistic regression 5-fold balanced accuracy: {lr_scores.mean():.4f}")
print()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].plot(
    np.arange(1, len(cumulative) + 1), cumulative, marker="o", markersize=3
)
axes[0].axhline(0.95, color="tab:red", linestyle="--", linewidth=1)
axes[0].axvline(n_95, color="tab:red", linestyle="--", linewidth=1)
axes[0].set_xlabel("Number of components")
axes[0].set_ylabel("Cumulative explained variance")
axes[0].set_title(f"PCA on breast cancer, 95 percent at {n_95} components")
axes[0].grid(True, alpha=0.3)

for label, marker in zip(np.unique(y_wine), ("o", "s", "^")):
    mask = y_wine == label
    axes[1].scatter(
        X_wine_lda[mask, 0], X_wine_lda[mask, 1], label=f"class {label}",
        marker=marker, s=28, alpha=0.8,
    )
axes[1].set_xlabel("LD1")
axes[1].set_ylabel("LD2")
axes[1].set_title("LDA on wine, 3 classes projected to 2D")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pca_variance.png", dpi=150)
plt.close()
print("Saved pca_variance.png")
