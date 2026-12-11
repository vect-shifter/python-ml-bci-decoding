"""How decision tree depth trades training accuracy for generalisation."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=400,
    n_features=15,
    n_informative=5,
    n_redundant=3,
    flip_y=0.12,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

depths = list(range(1, 16))
train_scores = []
test_scores = []

for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    train_scores.append(tree.score(X_train, y_train))
    test_scores.append(tree.score(X_test, y_test))

plt.figure(figsize=(8, 4.5))
plt.plot(depths, train_scores, marker="o", label="Train accuracy")
plt.plot(depths, test_scores, marker="s", label="Test accuracy")
plt.xlabel("Tree max_depth")
plt.ylabel("Accuracy")
plt.title("Decision tree: depth versus overfitting")
plt.xticks(depths)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("overfitting_curve.png", dpi=150)
plt.close()

print("Saved overfitting_curve.png")
print()
print(f"{'depth':>5} | {'train':>7} | {'test':>7}")
print("-" * 25)
for depth, train_acc, test_acc in zip(depths, train_scores, test_scores):
    print(f"{depth:>5} | {train_acc:>7.3f} | {test_acc:>7.3f}")

best_depth = depths[test_scores.index(max(test_scores))]
print()
print(f"Best test accuracy at depth {best_depth}: {max(test_scores):.3f}")

forest = RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(X_train, y_train)
print(
    f"Random forest (no depth limit): "
    f"train {forest.score(X_train, y_train):.3f} | "
    f"test {forest.score(X_test, y_test):.3f}"
)
