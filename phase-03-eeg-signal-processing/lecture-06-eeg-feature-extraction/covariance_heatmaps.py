"""Class-averaged covariance heatmaps for two motor imagery classes.

Simulates 40 seeded left-hand and 40 right-hand EEG trials on six channels,
computes the (6, 6) sample covariance matrix of every trial, averages the
matrices inside each class, and plots the two class means plus their contrast.

Prints the covariance shape and the condition number of each class mean, and
writes covariance_heatmaps.png next to this script at dpi=150. There is no
network access and no dataset to download: everything is simulated here.

Run it from this folder:

    python covariance_heatmaps.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

CH_NAMES = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
SFREQ = 250.0
N_SECONDS = 3.0
N_TRIALS = 40
N_TIMES = int(N_SECONDS * SFREQ)
TIMES = np.arange(N_TIMES) / SFREQ
rng = np.random.default_rng(42)

# Every channel carries 4 uV of white noise and a shared 10 Hz rhythm of 6 uV.
NOISE_UV = 4.0
SHARED_AMP_UV = 6.0
MU_HZ = 10.0


def simulate_class(c3_amp, c4_amp):
    """Return (N_TRIALS, n_channels, n_times) trials for one imagery class.

    Each trial is white noise, plus the shared 10 Hz rhythm on every channel,
    plus a class-specific 10 Hz component on C3 and on C4. The two amplitudes
    are what makes the two classes separable.
    """
    trials = np.zeros((N_TRIALS, len(CH_NAMES), N_TIMES))
    for i in range(N_TRIALS):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        trial = rng.normal(0.0, NOISE_UV, size=(len(CH_NAMES), N_TIMES))
        shared = SHARED_AMP_UV * np.sin(2.0 * np.pi * MU_HZ * TIMES + phase)
        trial += shared[None, :]
        trial[1] += c3_amp * np.sin(2.0 * np.pi * MU_HZ * TIMES + phase)  # C3
        trial[3] += c4_amp * np.sin(2.0 * np.pi * MU_HZ * TIMES + phase)  # C4
        trials[i] = trial
    return trials


def mean_covariance(trials):
    """Average the per-trial (n_channels, n_channels) covariances over trials."""
    covs = np.array([np.cov(trial) for trial in trials])
    return covs.mean(axis=0)


# Left hand desynchronises the right hemisphere, so C4 keeps less mu.
x_left = simulate_class(c3_amp=16.0, c4_amp=5.0)
# Right hand desynchronises the left hemisphere, so C3 keeps less mu.
x_right = simulate_class(c3_amp=5.0, c4_amp=16.0)

cov_left = mean_covariance(x_left)
cov_right = mean_covariance(x_right)
cov_diff = cov_left - cov_right

print(f"Simulated {N_TRIALS} left-hand and {N_TRIALS} right-hand trials.")
print(f"Channels: {', '.join(CH_NAMES)}  ({len(CH_NAMES)})")
print(f"Samples per trial: {N_TIMES}  ({N_SECONDS:.0f} s at {SFREQ:.0f} Hz)")
print()
print(f"Covariance shape per trial: {np.cov(x_left[0]).shape}")
print(
    f"Left-hand mean covariance:   shape {cov_left.shape}, "
    f"condition number {np.linalg.cond(cov_left):.2f}"
)
print(
    f"Right-hand mean covariance:  shape {cov_right.shape}, "
    f"condition number {np.linalg.cond(cov_right):.2f}"
)
print()
print("Variance contrast, left minus right:")
print(f"  C3  {cov_diff[1, 1]:+9.2f}")
print(f"  C4  {cov_diff[3, 3]:+9.2f}")
print()

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
titles = [
    "Left-hand mean covariance",
    "Right-hand mean covariance",
    "Contrast, left minus right",
]
mats = [cov_left, cov_right, cov_diff]
cmaps = ["viridis", "viridis", "RdBu_r"]

for ax, title, mat, cmap in zip(axes, titles, mats, cmaps):
    if cmap == "RdBu_r":
        vmax = float(np.max(np.abs(mat)))
        vmin = -vmax
    else:
        vmin = 0.0
        vmax = float(np.max(mat))
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(CH_NAMES)))
    ax.set_yticks(range(len(CH_NAMES)))
    ax.set_xticklabels(CH_NAMES)
    ax.set_yticklabels(CH_NAMES)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)

fig.tight_layout()
fig.savefig("covariance_heatmaps.png", dpi=150)
plt.close(fig)
print("Wrote covariance_heatmaps.png")
print()
print("The two class means differ most on the C3 and C4 diagonal entries.")
print("That is the contralateral ERD: left-hand imagery desynchronises C4, so")
print("the left-hand mean has more variance at C3 and less at C4, and the")
print("contrast panel makes that sign pattern visible. CSP in L4.2 solves for")
print("the spatial filters that maximise exactly this ratio.")
