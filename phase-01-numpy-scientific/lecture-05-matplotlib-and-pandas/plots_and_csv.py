"""Three figures and one CSV table from the same synthetic EEG dataset.

Writes into the current folder:

    plot_1_stacked_eeg.png
    plot_2_channel_variance.png
    plot_3_topomap.png
    trial_summary.csv

The PNG files are build artifacts. Do not commit them.
"""

import matplotlib

matplotlib.use("Agg")  # draw to files, never open a window

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

CH_NAMES = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4"]
SFREQ = 250.0
N_TRIALS = 40
N_TIMES = int(2.0 * SFREQ)
TIMES = np.arange(N_TIMES) / SFREQ

rng = np.random.default_rng(42)
X = rng.normal(0.0, 6.0, size=(N_TRIALS, len(CH_NAMES), N_TIMES))
labels = np.array(["left"] * 20 + ["right"] * 20)

# A 10 Hz rhythm on the electrode opposite the imagined hand. Left hand
# imagery raises C3, right hand imagery raises C4.
alpha = np.sin(2 * np.pi * 10.0 * TIMES)
for i in range(N_TRIALS):
    if labels[i] == "left":
        X[i, 3] += 15.0 * alpha
    else:
        X[i, 5] += 15.0 * alpha

print(f"Synthetic data: {X.shape}, {len(CH_NAMES)} channels at {SFREQ:.0f} Hz")
print()

# ---------------------------------------------------------------- figure 1
spacing = 55.0
fig1, ax1 = plt.subplots(figsize=(9, 5))
for idx, name in enumerate(CH_NAMES):
    offset = (len(CH_NAMES) - 1 - idx) * spacing
    ax1.plot(TIMES, X[0, idx] + offset, linewidth=0.9, label=name)

ax1.set_yticks([(len(CH_NAMES) - 1 - idx) * spacing for idx in range(len(CH_NAMES))])
ax1.set_yticklabels(CH_NAMES)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Channel (offset for readability)")
ax1.set_title("Stacked multi-channel EEG, trial 0 (left hand)")
ax1.grid(True, axis="x", alpha=0.3)
fig1.tight_layout()
fig1.savefig("plot_1_stacked_eeg.png", dpi=150)
plt.close(fig1)
print("Wrote plot_1_stacked_eeg.png")
print("  Nine traces would overlap without the offset, because every")
print("  channel sits around 0 uV. The offset moves channel i up by")
print(f"  {spacing:.0f} uV per row and the y ticks carry the names instead of")
print("  the numbers. Trial 0 is a left trial, so C3 shows the 10 Hz rhythm.")
print()

# ---------------------------------------------------------------- figure 2
ch_var = X.var(axis=(0, 2))
fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.bar(CH_NAMES, ch_var, color="#4C78A8")
ax2.set_xlabel("Channel")
ax2.set_ylabel("Mean variance (uV^2)")
ax2.set_title("Mean variance per channel, all 40 trials")
ax2.grid(True, axis="y", alpha=0.3)
fig2.tight_layout()
fig2.savefig("plot_2_channel_variance.png", dpi=150)
plt.close(fig2)
print("Wrote plot_2_channel_variance.png")
print("  Variance over time, averaged over trials. C3 and C4 stand out")
print("  because half the trials carry the 10 Hz rhythm on each of them.")
print(f"  C3 {ch_var[3]:.1f}, C4 {ch_var[5]:.1f}, Cz {ch_var[4]:.1f} uV^2")
print()

# ---------------------------------------------------------------- figure 3
info = mne.create_info(ch_names=CH_NAMES, sfreq=SFREQ, ch_types="eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))

fig3, ax3 = plt.subplots(figsize=(4.5, 4))
im, _ = mne.viz.plot_topomap(ch_var, info, axes=ax3, names=CH_NAMES, show=False)
fig3.colorbar(im, ax=ax3, shrink=0.8, label="Variance (uV^2)")
ax3.set_title("Channel variance on the scalp")
fig3.tight_layout()
fig3.savefig("plot_3_topomap.png", dpi=150)
plt.close(fig3)
print("Wrote plot_3_topomap.png")
print("  The same nine numbers, placed at their 10-20 electrode positions")
print("  and interpolated across the scalp. Two bright patches over the")
print("  left and right sensorimotor areas, which is what the data encodes.")
print()

# ---------------------------------------------------------------- the CSV
trial_vars = X.var(axis=2)
df = pd.DataFrame(
    {
        "trial_id": np.arange(N_TRIALS),
        "label": labels,
        "c3_var": np.round(trial_vars[:, 3], 2),
        "c4_var": np.round(trial_vars[:, 5], 2),
    }
)
df.to_csv("trial_summary.csv", index=False)
print("Wrote trial_summary.csv")
print("  index=False matters. Without it pandas writes a leading unnamed")
print("  column of row numbers, and the next read_csv turns it into a")
print("  column called Unnamed: 0.")
print()
print("First five rows:")
print(df.head().to_string(index=False))
print()
print("Mean variance per class:")
print(df.groupby("label")[["c3_var", "c4_var"]].mean().round(2).to_string())
print()
print("The left class has mean C3 variance well above C4, and the right")
print("class is the mirror image. A single threshold on one of these two")
print("columns is already a usable decoder.")
