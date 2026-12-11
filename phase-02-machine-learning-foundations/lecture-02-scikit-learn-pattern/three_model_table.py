"""Lecture L2.2 output: three models, same fit and predict pattern."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Samples: {X.shape[0]}, features: {X.shape[1]}")
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
print(f"Positive class: {y.mean():.0%} of all rows")
print()

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", random_state=42),
}

print(f"{'Model':<22} | {'Train Acc':>9} | {'Test Acc':>9}")
print("-" * 46)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train_sc))
    test_acc = accuracy_score(y_test, model.predict(X_test_sc))
    print(f"{name:<22} | {train_acc:>9.4f} | {test_acc:>9.4f}")
