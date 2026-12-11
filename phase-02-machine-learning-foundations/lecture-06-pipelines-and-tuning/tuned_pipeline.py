"""A tuned pipeline, and an honest estimate of what the tuning bought."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)

pipe = make_pipeline(StandardScaler(), SVC(random_state=42))
param_grid = {
    "svc__C": [0.1, 1.0, 10.0],
    "svc__gamma": ["scale", 0.01, 0.1],
}

inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipe, param_grid=param_grid, cv=inner_cv, scoring="balanced_accuracy", n_jobs=-1
)

nested_scores = cross_val_score(
    grid, X, y, cv=outer_cv, scoring="balanced_accuracy"
)
print(f"Rows: {X.shape[0]}, features: {X.shape[1]}")
print(f"Grid combinations: {3 * 3} per inner fold")
print()
print("Outer fold scores (untouched by the search):")
for fold, score in enumerate(nested_scores, start=1):
    print(f"  fold {fold}: {score:.4f}")
print(
    f"Nested CV balanced accuracy: "
    f"{nested_scores.mean():.4f} +/- {nested_scores.std():.4f}"
)
print()

grid.fit(X, y)
print(f"Best inner CV score, for comparison: {grid.best_score_:.4f}")
print(f"Best hyperparameters: {grid.best_params_}")
