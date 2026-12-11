"""Why raw accuracy lies on imbalanced data, and what to report instead."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=600,
    n_features=12,
    n_informative=5,
    weights=[0.90, 0.10],
    flip_y=0.02,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = {
    "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
    "LogisticRegression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    ),
}

print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
print(f"Positive class in training: {y_train.mean():.1%}")
print(f"Positive class in test:     {y_test.mean():.1%}")
print()

header = f"{'Model':<20} | {'Acc':>6} | {'BalAcc':>6} | {'AUC':>6} | {'Kappa':>6}"
print(header)
print("-" * len(header))

rows = []
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    balanced = balanced_accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    kappa = cohen_kappa_score(y_test, y_pred)

    rows.append((name, accuracy, balanced, auc, kappa))
    print(f"{name:<20} | {accuracy:>6.3f} | {balanced:>6.3f} | {auc:>6.3f} | {kappa:>6.3f}")

print()
dummy = rows[0]
print(f"The dummy model scores {dummy[1]:.3f} accuracy and {dummy[2]:.3f} balanced accuracy.")
print(f"Its kappa is {dummy[4]:.3f} and its AUC is {dummy[3]:.3f}.")
print("Read the balanced accuracy, not the accuracy, on data like this.")

best = max(rows[1:], key=lambda row: row[4])
print()
print(f"Best real model by kappa: {best[0]} ({best[4]:.3f})")
print(f"Predicted positives for that model: {int(np.sum(models[best[0]].predict(X_test_sc)))} of {len(X_test)}")
