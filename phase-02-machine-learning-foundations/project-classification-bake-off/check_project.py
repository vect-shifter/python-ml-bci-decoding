"""Grade the Phase 2 project: classification bake-off.

Run from this folder:

    python check_project.py

The checker imports bake_off.py and leakage_demo.py, calls the required
functions, and checks that the whole protocol is in place. It prints PASS or FAIL
for each criterion in the README and does not stop at the first failure.

It runs the bake-off once, so expect 20 to 60 seconds.
"""

import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def load_module(name):
    try:
        return importlib.import_module(name), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    project, project_error = load_module("bake_off")
    if project is None:
        print("Could not import bake_off.py")
        print(project_error)
        print("Fix the error above, then run the checker again.")
        return 1

    # ---------------------------------------------------------------- data
    X = y = None
    data_error = None
    try:
        X, y = project.load_data()
    except Exception as exc:
        data_error = f"{type(exc).__name__}: {exc}"

    data_ok = (
        X is not None
        and y is not None
        and getattr(X, "shape", None) == (569, 30)
        and len(y) == 569
        and set(np.unique(y)) == {0, 1}
    )
    check(
        "1 load_data returns 569 rows, 30 features, two classes",
        data_ok,
        f"expected shape (569, 30) and binary labels, got "
        f"{None if X is None else getattr(X, 'shape', 'no shape')!r}"
        + (f" (error: {data_error})" if data_error else ""),
    )

    # ---------------------------------------------------------------- splitters
    inner_cv = outer_cv = None
    splitter_error = None
    try:
        inner_cv, outer_cv = project.make_splitters()
    except Exception as exc:
        splitter_error = f"{type(exc).__name__}: {exc}"

    inner_ok = (
        inner_cv is not None
        and getattr(inner_cv, "n_splits", None) == 3
        and getattr(inner_cv, "shuffle", False) is True
    )
    check(
        "2a inner splitter is 3-fold stratified with shuffle",
        inner_ok,
        f"expected StratifiedKFold(n_splits=3, shuffle=True, ...), got "
        f"{type(inner_cv).__name__} with n_splits="
        f"{getattr(inner_cv, 'n_splits', None)!r}"
        + (f" (error: {splitter_error})" if splitter_error else ""),
    )
    outer_ok = (
        outer_cv is not None
        and getattr(outer_cv, "n_splits", None) == 5
        and getattr(outer_cv, "shuffle", False) is True
    )
    check(
        "2b outer splitter is 5-fold stratified with shuffle",
        outer_ok,
        f"expected StratifiedKFold(n_splits=5, shuffle=True, ...), got "
        f"{type(outer_cv).__name__} with n_splits="
        f"{getattr(outer_cv, 'n_splits', None)!r}",
    )

    # ---------------------------------------------------------------- models
    models = None
    models_error = None
    try:
        models = project.build_models()
    except Exception as exc:
        models_error = f"{type(exc).__name__}: {exc}"

    models_ok = isinstance(models, dict) and len(models) >= 5
    check(
        "3a at least five models",
        models_ok,
        f"expected a dict of five or more entries, got "
        f"{None if not isinstance(models, dict) else len(models)!r}"
        + (f" (error: {models_error})" if models_error else ""),
    )

    def is_dummy(pipeline):
        return any(
            type(step).__name__ == "DummyClassifier"
            for _, step in getattr(pipeline, "steps", [])
        )

    dummy_names = []
    if isinstance(models, dict):
        for name, spec in models.items():
            pipeline = spec.get("pipeline") if isinstance(spec, dict) else None
            if pipeline is not None and is_dummy(pipeline):
                dummy_names.append(name)

    check(
        "3b dummy baseline included",
        bool(dummy_names),
        "add models['dummy'] with DummyClassifier(strategy='most_frequent')",
    )

    pipeline_ok = False
    pipeline_hint = "every entry needs {'pipeline': ..., 'param_grid': ...}"
    if isinstance(models, dict) and models:
        problems = []
        for name, spec in models.items():
            pipeline = spec.get("pipeline") if isinstance(spec, dict) else None
            steps = list(getattr(pipeline, "steps", []))
            if not steps:
                problems.append(f"{name}: not a Pipeline object")
                continue
            final = type(steps[-1][1]).__name__.lower()
            step_names = [step_name for step_name, _ in steps]
            needs_scaling = final in {"logisticregression", "svc"}
            has_scaling = any(
                key in step_names for key in ("standardscaler", "pca")
            )
            if needs_scaling and not has_scaling:
                problems.append(f"{name}: scaler is not inside the pipeline")
        pipeline_ok = not problems
        pipeline_hint = "; ".join(problems) if problems else pipeline_hint

    check(
        "4 every model is a Pipeline with its preprocessing inside",
        pipeline_ok,
        pipeline_hint,
    )

    grids_ok = False
    grids_hint = "real models need at least one tuned parameter"
    if isinstance(models, dict) and models:
        problems = []
        for name, spec in models.items():
            pipeline = spec.get("pipeline") if isinstance(spec, dict) else None
            grid = spec.get("param_grid") if isinstance(spec, dict) else None
            if is_dummy(pipeline):
                continue
            if not isinstance(grid, dict) or not grid:
                problems.append(f"{name}: empty param_grid")
            elif any("__" not in key for key in grid):
                problems.append(f"{name}: parameter names need step__parameter")
        grids_ok = not problems
        grids_hint = "; ".join(problems) if problems else grids_hint

    check(
        "5 tuned parameters use the step__parameter form",
        grids_ok,
        grids_hint,
    )

    # ------------------------------------------------------------ evaluation
    evaluation = None
    evaluation_error = None
    if models_ok and data_ok:
        try:
            evaluation = project.evaluate_models(models, X, y)
        except Exception as exc:
            evaluation_error = f"{type(exc).__name__}: {exc}"

    structure_ok = False
    structure_hint = "evaluate_models() returned nothing usable"
    if isinstance(evaluation, dict) and isinstance(models, dict):
        missing = set(models) - set(evaluation)
        bad = [
            name
            for name, metrics in evaluation.items()
            if not isinstance(metrics, dict)
            or not all(
                key in metrics
                and isinstance(metrics[key], (tuple, list))
                and len(metrics[key]) == 2
                for key in ("balanced_accuracy", "roc_auc", "kappa")
            )
        ]
        structure_ok = not missing and not bad
        if missing:
            structure_hint = f"missing results for {sorted(missing)}"
        elif bad:
            structure_hint = (
                f"each metric must be (mean, std), check {bad[:3]}"
            )

    check(
        "6 three metrics per model as mean and standard deviation",
        structure_ok,
        structure_hint + (f" (error: {evaluation_error})" if evaluation_error else ""),
    )

    def metric(name, key):
        if not isinstance(evaluation, dict):
            return None
        entry = evaluation.get(name)
        if not isinstance(entry, dict):
            return None
        value = entry.get(key)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return float(value[0])
        return None

    dummy_name = dummy_names[0] if dummy_names else None
    dummy_bal = metric(dummy_name, "balanced_accuracy") if dummy_name else None
    dummy_kappa = metric(dummy_name, "kappa") if dummy_name else None

    check(
        "7a dummy lands near chance on balanced accuracy",
        dummy_bal is not None and 0.40 <= dummy_bal <= 0.60,
        f"expected about 0.50, got {dummy_bal!r}",
    )
    check(
        "7b dummy kappa near zero",
        dummy_kappa is not None and abs(dummy_kappa) < 0.10,
        f"expected about 0.00, got {dummy_kappa!r}",
    )

    real_names = [name for name in (models or {}) if name not in dummy_names]
    real_scores = [metric(name, "balanced_accuracy") for name in real_names]
    real_ok = (
        bool(real_names)
        and all(score is not None and score > 0.85 for score in real_scores)
    )
    check(
        "8 four real models clearly beat the dummy",
        real_ok,
        f"expected every real model above 0.85 balanced accuracy, got "
        f"{dict(zip(real_names, real_scores))!r}",
    )

    in_range = []
    for name in (models or {}):
        for key in ("balanced_accuracy", "roc_auc", "kappa"):
            value = metric(name, key)
            if value is not None:
                in_range.append(-0.2 <= value <= 1.0)
    check(
        "9 every reported metric is in a sane range",
        bool(in_range) and all(in_range),
        "means outside -0.2 to 1.0 usually mean the wrong scoring key "
        "or an unweighted average",
    )

    # ------------------------------------------------------------- leakage
    leakage, leakage_error = load_module("leakage_demo")
    leaky = clean = None
    if leakage is not None:
        try:
            leaky = leakage.leaky_cv_mean()
            clean = leakage.clean_cv_mean()
        except Exception as exc:
            leakage_error = f"{type(exc).__name__}: {exc}"

    leakage_ok = (
        leaky is not None
        and clean is not None
        and leaky - clean > 0.15
    )
    check(
        "10a leakage demo shows more than 0.15 of inflation",
        leakage_ok,
        f"expected the leaky score well above the clean one, got "
        f"leaky {leaky!r} and clean {clean!r}"
        + (f" (error: {leakage_error})" if leakage_error else ""),
    )

    clean_ok = clean is not None and 0.30 <= clean <= 0.70
    check(
        "10b clean score stays near chance on pure noise",
        clean_ok,
        f"expected the clean score between 0.30 and 0.70, got {clean!r}",
    )

    # -------------------------------------------------------------- report
    report_path = os.path.join(HERE, "report.md")
    report_text = ""
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as handle:
            report_text = handle.read()

    lowered = report_text.lower()
    required = [
        "dataset",
        "leakage",
        "winner",
        "balanced accuracy",
        "roc",
        "kappa",
    ]
    missing_parts = [part for part in required if part not in lowered]
    table_rows = [
        line for line in report_text.splitlines() if line.strip().startswith("|")
    ]

    check(
        "11a report.md exists",
        bool(report_text),
        "copy report_template.md to report.md and fill it in",
    )
    check(
        "11b report covers dataset, results, leakage and winner",
        not missing_parts and len(table_rows) >= 6,
        f"missing sections: {missing_parts}. A results table needs at least "
        f"five model rows plus a header",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("Project complete. Phase 2 is finished.")
    else:
        print("Fix the failures above and run the checker again.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
