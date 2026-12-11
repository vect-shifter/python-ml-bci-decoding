"""The five stages of a supervised machine learning pipeline."""

import numpy as np

print("Supervised ML pipeline")
print()
print("  1. DATA          X (samples, features) and y (labels)")
print("  2. SPLIT         train and test, before any preprocessing")
print("  3. FIT           scaler, feature selection, model: train only")
print("  4. TRANSFORM     apply the frozen train objects to test")
print("  5. EVALUATE      compare train and test, check for overfitting")
print()

y_true = np.array([1.0, 2.0, 3.0, 4.0])
y_pred = np.array([1.0, 2.0, 3.0, 5.0])
mse = np.mean((y_true - y_pred) ** 2)
print(f"Regression example: MSE = {mse:.3f}")

y_true_cls = np.array([0, 1, 1, 0, 1, 0])
y_pred_cls = np.array([0, 1, 0, 0, 1, 1])
accuracy = np.mean(y_true_cls == y_pred_cls)
print(f"Classification example: accuracy = {accuracy:.0%}")

print()
print("Train and test scores:")
for train, test in [(0.55, 0.52), (0.91, 0.89), (0.98, 0.62)]:
    if train < 0.70 and test < 0.70:
        label = "underfitting"
    elif train - test > 0.15:
        label = "overfitting"
    else:
        label = "good fit"
    print(f"  train {train:.2f}  test {test:.2f}  ->  {label}")
