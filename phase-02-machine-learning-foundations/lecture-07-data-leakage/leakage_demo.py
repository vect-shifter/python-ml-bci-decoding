"""What leakage is worth, measured on pure random noise.

The data below has no signal at all. Any score above 0.50 is a lie.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
X_noise = rng.normal(size=(120, 2000))
y_noise = rng.integers(0, 2, size=120)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Experiment 1: 2000 random columns, random labels")
print(f"  True accuracy by construction: 0.500")
print()

# Leaky: feature selection sees all rows, including the validation rows.
X_leaky = SelectKBest(f_classif, k=20).fit_transform(X_noise, y_noise)
leaky_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
leaky_scores = cross_val_score(leaky_pipe, X_leaky, y_noise, cv=cv)

# Clean: selection is fitted inside each fold, on training rows only.
clean_pipe = make_pipeline(
    SelectKBest(f_classif, k=20),
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
clean_scores = cross_val_score(clean_pipe, X_noise, y_noise, cv=cv)

print(f"  Leaky, SelectKBest before CV:  {leaky_scores.mean():.3f}")
print(f"  Clean, SelectKBest in pipeline: {clean_scores.mean():.3f}")
print(f"  Artificial inflation:          +"
      f"{(leaky_scores.mean() - clean_scores.mean()) * 100:.1f} percentage points")
print()

print("Experiment 2: the same noise, scaled outside the fold")
leaky_scale = StandardScaler().fit_transform(X_noise)
scale_scores = cross_val_score(
    LogisticRegression(max_iter=1000), leaky_scale, y_noise, cv=cv
)
print(f"  Scaling before the split:      {scale_scores.mean():.3f}")
print("  Scaling alone barely moves the score here, because the mean of pure")
print("  noise carries no label information. The small excess is sampling noise")
print("  on 24-row folds. Selection is what invents the signal.")
print()

print("Experiment 3: group leakage on noise with a subject offset")
n_subjects = 8
subject_offsets = rng.normal(scale=3.0, size=(n_subjects, 20))
rows_per_subject = 30
X_subj = np.vstack([rng.normal(size=(rows_per_subject, 20)) + subject_offsets[s]
                    for s in range(n_subjects)])
y_subj = np.repeat(rng.integers(0, 2, size=n_subjects), rows_per_subject)
groups = np.repeat(np.arange(n_subjects), rows_per_subject)

random_cv = cross_val_score(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    X_subj, y_subj, cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
).mean()
group_cv = cross_val_score(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    X_subj, y_subj, cv=GroupKFold(n_splits=4), groups=groups,
).mean()

print(f"  Labels are random per subject, so truth is 0.50")
print(f"  Shuffled rows across subjects:  {random_cv:.3f}")
print(f"  GroupKFold by subject:          {group_cv:.3f}")
print()

print("Experiment 4: time order")
print("  TimeSeriesSplit keeps every training index before every test index.")
time_cv = TimeSeriesSplit(n_splits=4)
for fold, (train_idx, test_idx) in enumerate(time_cv.split(X_noise), start=1):
    gap_ok = train_idx.max() < test_idx.min()
    print(
        f"  fold {fold}: train {train_idx.min()}-{train_idx.max()}, "
        f"test {test_idx.min()}-{test_idx.max()}, ordered: {gap_ok}"
    )
