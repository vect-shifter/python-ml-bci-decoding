"""Phase 1 project: build and explore a synthetic motor imagery dataset.

Run:

    python explorer.py

When every TODO is finished, this writes three figures into figures/ and
channel_variance_summary.csv next to this file.

The checker imports this module and calls the functions by name, so keep the
names and the signatures exactly as they are.
"""

import matplotlib

matplotlib.use("Agg")

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
SFREQ = 250.0
N_TRIALS = 288
N_TIMES = 985
SEED = 42

C3 = CHANNELS.index("C3")
C4 = CHANNELS.index("C4")

HERE = pathlib.Path(__file__).resolve().parent
FIGURE_DIR = HERE / "figures"
CSV_PATH = HERE / "channel_variance_summary.csv"


# ---------------------------------------------------------------- dataset
def make_dataset():
    """Return (X, y) for 288 trials of 22 channels and 985 samples.

    X has shape (N_TRIALS, len(CHANNELS), N_TIMES) and dtype float64.
    y has shape (N_TRIALS,), is 0 for left hand and 1 for right hand, and
    contains 144 of each.

    The recipe:
      1. rng = np.random.default_rng(SEED)
      2. X = rng.normal(0.0, 6.0, size=(N_TRIALS, len(CHANNELS), N_TIMES))
      3. y = np.array([0] * 144 + [1] * 144)
      4. times = np.arange(N_TIMES) / SFREQ
      5. rhythm = np.sin(2 * np.pi * 10.0 * times)
      6. left trials get +12 * rhythm on C3 and -6 * rhythm on C4
      7. right trials get +12 * rhythm on C4 and -6 * rhythm on C3

    Step 6 and 7 are what makes the dataset decodable. Do them with boolean
    indexing on y, never with a loop over trials that touches samples.
    """
    # TODO
    pass


# ------------------------------------------------------------- normalising
def zscore_trials(X):
    """Return a new array with every (trial, channel) trace at mean 0, std 1.

    Use axis=2 with keepdims=True. The input array must not be modified,
    which means the result has to be a new array and the input untouched.
    """
    # TODO
    pass


# ---------------------------------------------------------------- averages
def class_averages(X, y):
    """Return {"left_hand": (22, 985), "right_hand": (22, 985)}.

    Average over trials only, so the channel and time axes survive.
    """
    # TODO
    pass


# ---------------------------------------------------------------- variance
def channel_variance(X, y):
    """Return a dict with per-channel variance for each class and their difference.

    Keys and shapes:

        "left_var":  (22,), variance over trials and time for y == 0
        "right_var": (22,), the same for y == 1
        "var_diff":  (22,), left_var - right_var

    Variance over trials and time means axis=(0, 2).
    """
    # TODO
    pass


# ------------------------------------------------------------------- table
def variance_table(X, y):
    """Return a 22-row DataFrame with columns channel, left_var, right_var, var_diff."""
    # TODO
    pass


# ------------------------------------------------------------------ figures
def plot_class_averages(avgs):
    """Two panels: C3 and C4, left-hand against right-hand, returning (fig, axes).

    Each panel plots two lines (one per class) against time in seconds, has a
    legend, and is titled with the channel name. sharedx is a good idea.
    """
    # TODO
    pass


def plot_channel_variance(var):
    """Bar chart of left_var and right_var for all 22 channels, returning (fig, ax).

    Grouped bars, channel names on the x axis rotated so they fit, and a legend.
    """
    # TODO
    pass


def plot_topomap(var):
    """Scalp map of var_diff, returning (fig, ax)."""
    # TODO
    pass


# --------------------------------------------------------------------- main
def main():
    out = make_dataset()
    if out is None:
        print("make_dataset() is not finished yet. Nothing to explore.")
        return
    X, y = out

    print(f"Dataset: shape {X.shape}, dtype {X.dtype}")
    print(f"  float64 {X.nbytes / 1e6:.2f} MB, float32 {X.nbytes / 2 / 1e6:.2f} MB")
    print(f"  {(y == 0).sum()} left-hand trials, {(y == 1).sum()} right-hand trials")
    print()

    avgs = class_averages(X, y)
    var = channel_variance(X, y)
    table = variance_table(X, y)

    FIGURE_DIR.mkdir(exist_ok=True)
    for name, builder, args in [
        ("class_averaged_c3_c4.png", plot_class_averages, (avgs,)),
        ("channel_variance.png", plot_channel_variance, (var,)),
        ("variance_topomap.png", plot_topomap, (var,)),
    ]:
        out = builder(*args)
        if out is None:
            print(f"{builder.__name__}() is not finished yet, skipping {name}")
            continue
        fig = out[0]
        fig.savefig(FIGURE_DIR / name, dpi=150)
        plt.close(fig)
        print(f"Wrote figures/{name}")

    table.to_csv(CSV_PATH, index=False)
    print(f"Wrote {CSV_PATH.name} with {len(table)} rows")
    print()
    print(table.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
