"""Grade the Phase 1 project: EEG data explorer.

Run from this folder:

    python check_project.py

The checker imports explorer.py, calls the required functions, and prints PASS or
FAIL for each criterion in the README. It does not stop at the first failure, so
one run shows everything that still needs work.

The last two checks run main() and look at the files it wrote. They are the only
checks with side effects, and they run last on purpose.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    import explorer as project
except Exception as exc:
    print("Could not import explorer.py")
    print(f"{type(exc).__name__}: {exc}")
    print("Fix the error above, then run the checker again.")
    raise SystemExit(1)


def safe_call(fn, *args):
    """Return (True, result) or (False, error message)."""
    if fn is None:
        return False, "function not found in explorer.py"
    try:
        return True, fn(*args)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    channels = getattr(project, "CHANNELS", [])
    n_channels = len(channels)
    expected_shape = (288, n_channels, 985)

    expected_channels = [
        "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
        "P1", "Pz", "P2", "POz",
    ]
    channel_ok = list(channels) == expected_channels

    make_dataset = getattr(project, "make_dataset", None)
    X = None
    y = None
    dataset_error = None
    try:
        out = make_dataset() if make_dataset is not None else None
        if isinstance(out, tuple) and len(out) == 2:
            X, y = out
    except Exception as exc:
        dataset_error = f"{type(exc).__name__}: {exc}"

    # ------------------------------------------------------------- dataset 1
    shape_ok = (
        X is not None
        and isinstance(X, np.ndarray)
        and X.shape == expected_shape
        and X.dtype == np.float64
    )
    check(
        "1 dataset has shape (288, 22, 985) and dtype float64",
        shape_ok,
        f"expected float64 {expected_shape}, got "
        f"{None if X is None else (X.shape, X.dtype)}"
        + (f" (error: {dataset_error})" if dataset_error else ""),
    )

    check(
        "2 the 22 channel names match the README",
        channel_ok and shape_ok,
        f"expected the 22 names from the README with a matching dataset, got "
        f"{n_channels} names",
    )

    labels_ok = (
        y is not None
        and isinstance(y, np.ndarray)
        and y.shape == (288,)
        and int((y == 0).sum()) == 144
        and int((y == 1).sum()) == 144
        and set(np.unique(y).tolist()) == {0, 1}
    )
    check(
        "3 labels are 144 zeros and 144 ones",
        labels_ok,
        f"expected 288 labels with 144 of each, got "
        f"{None if y is None else np.unique(y, return_counts=True)}",
    )

    again = None
    if make_dataset is not None:
        ok, again = safe_call(make_dataset)
    repeats_ok = (
        shape_ok
        and isinstance(again, tuple)
        and len(again) == 2
        and np.array_equal(again[0], X)
        and np.array_equal(again[1], y)
    )
    check(
        "4 the dataset is reproducible from the seed",
        repeats_ok,
        "two calls to make_dataset() must return identical arrays. Use "
        "np.random.default_rng(SEED), not the global np.random state.",
    )

    contrast_ok = False
    contrast_detail = "needs a finished dataset"
    if shape_ok and labels_ok:
        if "C3" in channels and "C4" in channels:
            i_c3 = channels.index("C3")
            i_c4 = channels.index("C4")
            left = X[y == 0]
            right = X[y == 1]
            left_c3 = left[:, i_c3, :].var()
            right_c3 = right[:, i_c3, :].var()
            left_c4 = left[:, i_c4, :].var()
            right_c4 = right[:, i_c4, :].var()
            contrast_ok = (
                left_c3 > right_c3 * 1.2 and right_c4 > left_c4 * 1.2
            )
            contrast_detail = (
                f"left C3 {left_c3:.1f} vs right C3 {right_c3:.1f}, "
                f"left C4 {left_c4:.1f} vs right C4 {right_c4:.1f}"
            )
    check(
        "5 left trials carry more C3 power and right trials more C4 power",
        contrast_ok,
        f"the 10 Hz rhythm is missing or on the wrong electrodes: "
        f"{contrast_detail}",
    )

    # ----------------------------------------------------------- z-scoring 2
    zscore_trials = getattr(project, "zscore_trials", None)
    Z = None
    z_error = None
    snapshot = X.copy() if shape_ok else None
    if shape_ok:
        try:
            Z = zscore_trials(X) if zscore_trials is not None else None
        except Exception as exc:
            z_error = f"{type(exc).__name__}: {exc}"

    z_ok = (
        Z is not None
        and isinstance(Z, np.ndarray)
        and Z.shape == X.shape
        and np.allclose(Z.mean(axis=2), 0.0, atol=1e-9)
        and np.allclose(Z.std(axis=2), 1.0, atol=1e-9)
    )
    check(
        "6 zscore_trials standardises every trace over time",
        z_ok,
        "expected the same shape with time means of 0 and time stds of 1. "
        "Use axis=2 with keepdims=True."
        + (f" (error: {z_error})" if z_error else ""),
    )

    untouched_ok = (
        z_ok and snapshot is not None and np.array_equal(X, snapshot)
    )
    check(
        "7 zscore_trials leaves the raw dataset unchanged",
        untouched_ok,
        "the raw array changed. Do the arithmetic into a new array instead of "
        "writing into a slice of X.",
    )

    # ------------------------------------------------------------ averages 3
    class_averages = getattr(project, "class_averages", None)
    avgs = None
    avg_error = None
    if shape_ok and labels_ok:
        try:
            avgs = class_averages(X, y) if class_averages is not None else None
        except Exception as exc:
            avg_error = f"{type(exc).__name__}: {exc}"

    avg_shape_ok = (
        isinstance(avgs, dict)
        and set(avgs) == {"left_hand", "right_hand"}
        and avgs["left_hand"].shape == (n_channels, 985)
        and avgs["right_hand"].shape == (n_channels, 985)
    )
    check(
        "8 class_averages returns (22, 985) for both classes",
        avg_shape_ok,
        f"expected a dict with left_hand and right_hand, each "
        f"({n_channels}, 985), got {None if avgs is None else list(avgs) if isinstance(avgs, dict) else type(avgs).__name__}"
        + (f" (error: {avg_error})" if avg_error else ""),
    )

    values_ok = (
        avg_shape_ok
        and np.allclose(avgs["left_hand"], X[y == 0].mean(axis=0), atol=1e-9)
        and np.allclose(avgs["right_hand"], X[y == 1].mean(axis=0), atol=1e-9)
    )
    check(
        "9 the averages are taken over trials only",
        values_ok,
        "the waveforms do not match X[y == 0].mean(axis=0). Collapse axis 0 "
        "and nothing else.",
    )

    # ------------------------------------------------------------ variance 4
    channel_variance = getattr(project, "channel_variance", None)
    var = None
    var_error = None
    if shape_ok and labels_ok:
        try:
            var = (
                channel_variance(X, y)
                if channel_variance is not None
                else None
            )
        except Exception as exc:
            var_error = f"{type(exc).__name__}: {exc}"

    var_shape_ok = (
        isinstance(var, dict)
        and set(var) == {"left_var", "right_var", "var_diff"}
        and all(np.shape(var[key]) == (n_channels,) for key in var)
    )
    check(
        "10 channel_variance returns three vectors of 22 values",
        var_shape_ok,
        "expected left_var, right_var and var_diff, each with 22 values, from "
        "axis=(0, 2)"
        + (f" (error: {var_error})" if var_error else ""),
    )

    diff_ok = (
        var_shape_ok
        and np.allclose(var["left_var"], X[y == 0].var(axis=(0, 2)), atol=1e-9)
        and np.allclose(var["right_var"], X[y == 1].var(axis=(0, 2)), atol=1e-9)
        and np.allclose(
            var["var_diff"], var["left_var"] - var["right_var"], atol=1e-9
        )
    )
    check(
        "11 var_diff is left minus right",
        diff_ok,
        "the vectors do not match X[y == 0].var(axis=(0, 2)) and "
        "X[y == 1].var(axis=(0, 2)), or var_diff is not their difference",
    )

    # --------------------------------------------------------------- table 5
    variance_table = getattr(project, "variance_table", None)
    table = None
    table_error = None
    if var_shape_ok:
        try:
            table = (
                variance_table(X, y) if variance_table is not None else None
            )
        except Exception as exc:
            table_error = f"{type(exc).__name__}: {exc}"

    table_ok = (
        isinstance(table, pd.DataFrame)
        and list(table.columns) == ["channel", "left_var", "right_var", "var_diff"]
        and len(table) == n_channels
    )
    check(
        "12 the table has the four columns and 22 rows",
        table_ok,
        f"expected columns ['channel', 'left_var', 'right_var', 'var_diff'] and "
        f"{n_channels} rows, got "
        f"{getattr(table, 'shape', None)}"
        + (f" (error: {table_error})" if table_error else ""),
    )

    channel_col_ok = (
        table_ok
        and list(table["channel"]) == list(channels)
        and np.allclose(
            table["var_diff"].to_numpy(float), var["var_diff"], atol=1e-9
        )
    )
    check(
        "13 the table rows follow the channel order",
        channel_col_ok,
        "the channel column must be the 22 names in order, and var_diff must "
        "match the array",
    )

    # ------------------------------------------------------------- figures 6
    plot_class_averages = getattr(project, "plot_class_averages", None)
    fig_avgs = None
    fig_avgs_error = None
    if avg_shape_ok:
        try:
            fig_avgs = (
                plot_class_averages(avgs)
                if plot_class_averages is not None
                else None
            )
        except Exception as exc:
            fig_avgs_error = f"{type(exc).__name__}: {exc}"

    avg_plot_ok = (
        isinstance(fig_avgs, tuple)
        and len(fig_avgs) == 2
        and len(np.atleast_1d(fig_avgs[1])) == 2
        and all(len(ax.lines) >= 2 for ax in np.atleast_1d(fig_avgs[1]))
    )
    check(
        "14 the class average figure has two panels with two lines each",
        avg_plot_ok,
        "expected (fig, axes) with two panels, each plotting one line per class"
        + (f" (error: {fig_avgs_error})" if fig_avgs_error else ""),
    )

    plot_channel_variance = getattr(project, "plot_channel_variance", None)
    fig_var = None
    fig_var_error = None
    if var_shape_ok:
        try:
            fig_var = (
                plot_channel_variance(var)
                if plot_channel_variance is not None
                else None
            )
        except Exception as exc:
            fig_var_error = f"{type(exc).__name__}: {exc}"

    var_plot_ok = (
        isinstance(fig_var, tuple)
        and len(fig_var) == 2
        and len(fig_var[1].patches) == 2 * n_channels
        and fig_var[1].get_xlabel() != ""
    )
    check(
        "15 the variance figure has 22 grouped bars per class",
        var_plot_ok,
        f"expected 44 bars and a labelled x axis, got "
        f"{len(fig_var[1].patches) if isinstance(fig_var, tuple) else 'no figure'} bars"
        + (f" (error: {fig_var_error})" if fig_var_error else ""),
    )

    plot_topomap = getattr(project, "plot_topomap", None)
    fig_topo = None
    fig_topo_error = None
    if var_shape_ok:
        try:
            fig_topo = (
                plot_topomap(var) if plot_topomap is not None else None
            )
        except Exception as exc:
            fig_topo_error = f"{type(exc).__name__}: {exc}"

    topo_ok = (
        isinstance(fig_topo, tuple)
        and len(fig_topo) == 2
        and len(getattr(fig_topo[1], "images", [])) >= 1
    )
    check(
        "16 the topomap figure draws an image",
        topo_ok,
        "expected (fig, ax) with the scalp image from mne.viz.plot_topomap"
        + (f" (error: {fig_topo_error})" if fig_topo_error else ""),
    )

    for fig in (fig_avgs, fig_var, fig_topo):
        if isinstance(fig, tuple) and len(fig) == 2:
            try:
                import matplotlib.pyplot as plt

                plt.close(fig[0])
            except Exception:
                pass

    # ---------------------------------------------------------------- files
    main = getattr(project, "main", None)
    if main is not None:
        try:
            main()
        except Exception as exc:
            print(f"note: main() raised {type(exc).__name__}: {exc}")

    figure_dir = os.path.join(HERE, "figures")
    expected_figures = [
        "class_averaged_c3_c4.png",
        "channel_variance.png",
        "variance_topomap.png",
    ]
    figures_ok = all(
        os.path.exists(os.path.join(figure_dir, name))
        for name in expected_figures
    )
    check(
        "17 main() writes the three figures into figures/",
        figures_ok,
        "expected class_averaged_c3_c4.png, channel_variance.png and "
        "variance_topomap.png in figures/",
    )

    csv_path = os.path.join(HERE, "channel_variance_summary.csv")
    reloaded = None
    if os.path.exists(csv_path):
        try:
            reloaded = pd.read_csv(csv_path)
        except Exception:
            reloaded = None

    csv_ok = (
        isinstance(reloaded, pd.DataFrame)
        and list(reloaded.columns) == ["channel", "left_var", "right_var", "var_diff"]
        and len(reloaded) == n_channels
        and not any(str(col).startswith("Unnamed") for col in reloaded.columns)
    )
    check(
        "18 the CSV reloads cleanly with index=False",
        csv_ok,
        f"expected the four columns and {n_channels} rows with no Unnamed "
        f"column, got {None if reloaded is None else list(reloaded.columns)}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("Project complete. Phase 1 is finished.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
