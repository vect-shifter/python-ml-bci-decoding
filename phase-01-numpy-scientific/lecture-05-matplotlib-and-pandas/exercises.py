"""Exercises for Lecture L1.5: matplotlib and pandas.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import os
import tempfile

import matplotlib

matplotlib.use("Agg")  # no windows, so the checker runs anywhere

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- Exercise 1
def build_trial_dataframe(X, labels):
    """One row per trial, with per-trial variance for channels 1 and 2.

    X has shape (n_trials, 4, n_times). Channel 1 is C3, channel 2 is C4.
    Return a DataFrame with exactly these columns, in this order:

        trial_id, label, c3_var, c4_var
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 2
def summarize_by_label(df):
    """Mean c3_var and c4_var for each label in df."""
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 3
def save_and_reload_csv(df, filepath):
    """Write df to filepath without the index, then read it back and return it."""
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 4
def plot_stacked_traces(trial_2d, ch_names, sfreq=250.0, spacing=50.0):
    """Stacked traces, one per channel, returning (fig, ax).

    trial_2d has shape (n_channels, n_times). Offset channel i by
    (n_channels - 1 - i) * spacing so the first channel sits on top.
    Set the y ticks to those offsets, the tick labels to ch_names, the
    x label to "Time (s)", and the title to "Stacked EEG Traces".
    """
    # TODO
    pass


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    rng = np.random.default_rng(42)
    n_trials, n_times = 20, 250
    t = np.arange(n_times) / 250.0
    X = rng.normal(0.0, 5.0, size=(n_trials, 4, n_times))
    labels = np.array(["left"] * 10 + ["right"] * 10)
    X[:10, 1] += 14.0 * np.sin(2 * np.pi * 10.0 * t)
    X[10:, 2] += 14.0 * np.sin(2 * np.pi * 10.0 * t)

    # ------------------------------------------------------------ exercise 1
    df = None
    df_error = None
    try:
        df = build_trial_dataframe(X, labels)
    except Exception as exc:
        df_error = f"{type(exc).__name__}: {exc}"

    check(
        "1a returns a DataFrame with the four named columns",
        isinstance(df, pd.DataFrame)
        and list(df.columns) == ["trial_id", "label", "c3_var", "c4_var"],
        f"expected columns ['trial_id', 'label', 'c3_var', 'c4_var'], got "
        f"{getattr(df, 'columns', None)!r}"
        + (f" (error: {df_error})" if df_error else ""),
    )

    rows_ok = isinstance(df, pd.DataFrame) and len(df) == n_trials
    check(
        "1b one row per trial",
        rows_ok,
        f"expected {n_trials} rows, got {getattr(df, 'shape', None)!r}",
    )

    values_ok = (
        isinstance(df, pd.DataFrame)
        and "c3_var" in df.columns
        and "c4_var" in df.columns
        and np.allclose(
            df["c3_var"].to_numpy(), np.round(X.var(axis=2)[:, 1], 2), atol=1e-9
        )
        and np.allclose(
            df["c4_var"].to_numpy(), np.round(X.var(axis=2)[:, 2], 2), atol=1e-9
        )
    )
    check(
        "1c variances come from the right channels",
        values_ok,
        "c3_var must be X.var(axis=2)[:, 1] and c4_var must be "
        "X.var(axis=2)[:, 2], rounded to 2 decimals",
    )

    # ------------------------------------------------------------ exercise 2
    summary = None
    summary_error = None
    try:
        summary = summarize_by_label(df) if isinstance(df, pd.DataFrame) else None
    except Exception as exc:
        summary_error = f"{type(exc).__name__}: {exc}"

    summary_shape_ok = (
        isinstance(summary, pd.DataFrame)
        and list(summary.columns) == ["c3_var", "c4_var"]
    )
    check(
        "2a the summary is a DataFrame with the two variance columns",
        summary_shape_ok,
        f"expected columns ['c3_var', 'c4_var'], got "
        f"{getattr(summary, 'columns', None)!r}"
        + (f" (error: {summary_error})" if summary_error else ""),
    )

    contrast_ok = (
        summary_shape_ok
        and summary.loc["left", "c3_var"] > summary.loc["right", "c3_var"] + 50.0
    )
    check(
        "2b left trials have much higher C3 variance",
        contrast_ok,
        "the left class should beat the right class on c3_var by more than "
        "50 uV^2. Group by label and take the mean.",
    )

    # ------------------------------------------------------------ exercise 3
    reloaded = None
    csv_error = None
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "trial_summary.csv")
        try:
            reloaded = save_and_reload_csv(df, path) if isinstance(df, pd.DataFrame) else None
        except Exception as exc:
            csv_error = f"{type(exc).__name__}: {exc}"

        columns_ok = (
            isinstance(reloaded, pd.DataFrame)
            and isinstance(df, pd.DataFrame)
            and list(reloaded.columns) == list(df.columns)
        )
        expected_columns = list(df.columns) if isinstance(df, pd.DataFrame) else None
        check(
            "3a the reloaded table has exactly the same columns",
            columns_ok,
            f"expected {expected_columns}, got "
            f"{getattr(reloaded, 'columns', None)!r}. Pass index=False to "
            "to_csv."
            + (f" (error: {csv_error})" if csv_error else ""),
        )

        check(
            "3b the reloaded table still has 20 rows",
            isinstance(reloaded, pd.DataFrame) and len(reloaded) == n_trials,
            f"expected {n_trials} rows, got {getattr(reloaded, 'shape', None)!r}",
        )

        numeric_ok = (
            isinstance(reloaded, pd.DataFrame)
            and isinstance(df, pd.DataFrame)
            and "c3_var" in reloaded.columns
            and np.allclose(
                reloaded["c3_var"].to_numpy(float),
                df["c3_var"].to_numpy(float),
                atol=1e-9,
            )
        )
        check(
            "3c the numbers survive the round trip",
            numeric_ok,
            "reloaded c3_var does not match the DataFrame you saved",
        )

    # ------------------------------------------------------------ exercise 4
    ch_names = ["Fz", "C3", "C4", "Pz"]
    out = None
    plot_error = None
    try:
        out = plot_stacked_traces(X[0], ch_names, sfreq=250.0, spacing=50.0)
    except Exception as exc:
        plot_error = f"{type(exc).__name__}: {exc}"

    returns_ok = isinstance(out, tuple) and len(out) == 2
    fig = out[0] if returns_ok else None
    ax = out[1] if returns_ok else None

    check(
        "4a returns a (fig, ax) pair",
        returns_ok,
        f"expected a tuple of two objects, got {type(out).__name__}"
        + (f" (error: {plot_error})" if plot_error else ""),
    )

    lines_ok = returns_ok and hasattr(ax, "lines") and len(ax.lines) == len(ch_names)
    check(
        "4b one line per channel",
        lines_ok,
        f"expected {len(ch_names)} lines, got "
        f"{len(getattr(ax, 'lines', [])) if returns_ok else 'no axes'}",
    )

    label_ok = returns_ok and ax.get_xlabel() == "Time (s)"
    check(
        "4c the x axis is labelled Time (s)",
        label_ok,
        f"expected 'Time (s)', got "
        f"{getattr(ax, 'get_xlabel', lambda: None)()!r}",
    )

    ticks_ok = (
        returns_ok
        and [tick.get_text() for tick in ax.get_yticklabels()] == ch_names
    )
    check(
        "4d the y tick labels are the channel names",
        ticks_ok,
        "expected the channel names in order. Use set_yticks and "
        "set_yticklabels.",
    )

    if fig is not None:
        plt.close(fig)

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L1.5 complete. Phase 1 is finished.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
