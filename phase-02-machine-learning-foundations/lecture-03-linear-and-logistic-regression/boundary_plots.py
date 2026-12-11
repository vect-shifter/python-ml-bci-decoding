"""How the logistic regression boundary changes with C."""

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=200,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    class_sep=1.1,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

c_values = [0.01, 1.0, 100.0]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, c_val in zip(axes, c_values):
    clf = LogisticRegression(C=c_val, random_state=42)
    clf.fit(X_train_sc, y_train)

    train_acc = clf.score(X_train_sc, y_train)
    test_acc = clf.score(X_test_sc, y_test)
    weight_norm = (clf.coef_ ** 2).sum() ** 0.5

    DecisionBoundaryDisplay.from_estimator(
        clf, X_train_sc, ax=ax, response_method="predict_proba", alpha=0.3
    )
    ax.scatter(X_train_sc[:, 0], X_train_sc[:, 1], c=y_train, edgecolors="k", s=25)
    ax.set_title(
        f"C = {c_val}\n"
        f"train {train_acc:.2f} | test {test_acc:.2f}\n"
        f"||w|| = {weight_norm:.2f}"
    )

plt.tight_layout()
plt.savefig("decision_boundaries.png", dpi=150)
print("Saved decision_boundaries.png")
print("C values, weight norms, and test accuracy:")

for c_val in c_values:
    clf = LogisticRegression(C=c_val, random_state=42).fit(X_train_sc, y_train)
    weight_norm = (clf.coef_ ** 2).sum() ** 0.5
    print(f"  C={c_val:<6} ||w||={weight_norm:5.2f}  test={clf.score(X_test_sc, y_test):.3f}")
