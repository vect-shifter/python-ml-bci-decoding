"""Exercises for Lecture L2.1: what machine learning actually is.

Run:

    python exercises.py

Replace every `None` with your answer, and complete the function bodies. Do not
edit anything below the "self-check" line. The checker prints PASS or FAIL for
each check and keeps going, so all nine results appear in one run.
"""

import numpy as np

# ---------------------------------------------------------------- Exercise 1
# One of: "supervised", "unsupervised", "ssl"
#   task_a: predicting left versus right hand imagery from labelled EEG trials
#   task_b: grouping unlabelled brain scans into three natural clusters
#   task_c: masking 20 percent of raw unlabelled EEG and reconstructing it
task_a = None  # TODO
task_b = None  # TODO
task_c = None  # TODO


# ---------------------------------------------------------------- Exercise 2
def compute_mse(y_true, y_pred):
    """Return mean((y_true - y_pred) ** 2) as a float."""
    # TODO: use NumPy
    pass


# ---------------------------------------------------------------- Exercise 3
def compute_accuracy(y_true, y_pred):
    """Return the fraction of exact matches, between 0.0 and 1.0."""
    # TODO: use NumPy
    pass


# ---------------------------------------------------------------- Exercise 4
def diagnose_fit(train_acc, test_acc):
    """Return "underfitting", "overfitting", or "good_fit".

    Rules:
      train_acc < 0.70 and test_acc < 0.70  -> "underfitting"
      train_acc - test_acc > 0.15           -> "overfitting"
      otherwise                             -> "good_fit"
    """
    # TODO: implement the three rules
    pass


# ---------------------------------------------------------------- Exercise 5
# "parameter" if the model learns it during fit,
# "hyperparameter" if a human chooses it before fit.
ml_terms = {
    "linear_regression_weights": None,  # TODO
    "tree_max_depth": None,             # TODO
    "learning_rate": None,              # TODO
    "neural_net_biases": None,          # TODO
}


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    check("1a task_a", task_a == "supervised", f'expected "supervised", got {task_a!r}')
    check("1b task_b", task_b == "unsupervised", f'expected "unsupervised", got {task_b!r}')
    check("1c task_c", task_c == "ssl", f'expected "ssl", got {task_c!r}')

    y_true = np.array([2.0, 4.0, 6.0])
    y_pred = np.array([2.5, 3.5, 5.0])
    mse = compute_mse(y_true, y_pred)
    check(
        "2 compute_mse",
        mse is not None and abs(mse - 0.5) < 1e-6,
        f"expected 0.5, got {mse!r}",
    )

    c_true = np.array([0, 1, 1, 0, 1])
    c_pred = np.array([0, 1, 0, 0, 1])
    accuracy = compute_accuracy(c_true, c_pred)
    check(
        "3 compute_accuracy",
        accuracy is not None and abs(accuracy - 0.8) < 1e-9,
        f"expected 0.8, got {accuracy!r}",
    )

    check(
        "4a overfitting",
        diagnose_fit(0.98, 0.62) == "overfitting",
        f'expected "overfitting" for 0.98 / 0.62, got {diagnose_fit(0.98, 0.62)!r}',
    )
    check(
        "4b underfitting",
        diagnose_fit(0.55, 0.52) == "underfitting",
        f'expected "underfitting" for 0.55 / 0.52, got {diagnose_fit(0.55, 0.52)!r}',
    )
    check(
        "4c good fit",
        diagnose_fit(0.91, 0.88) == "good_fit",
        f'expected "good_fit" for 0.91 / 0.88, got {diagnose_fit(0.91, 0.88)!r}',
    )

    expected_terms = {
        "linear_regression_weights": "parameter",
        "tree_max_depth": "hyperparameter",
        "learning_rate": "hyperparameter",
        "neural_net_biases": "parameter",
    }
    check(
        "5 parameters versus hyperparameters",
        ml_terms == expected_terms,
        f"expected {expected_terms}, got {ml_terms!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L2.1 complete. Move on to L2.2.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
