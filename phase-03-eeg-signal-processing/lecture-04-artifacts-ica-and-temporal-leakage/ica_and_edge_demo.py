"""Two demos in one script.

Part A fits ICA on the first half of a recording, finds the blink component
using only that half, and applies the frozen ICA to the second half.

Part B shows what zero-phase filtering does across a split boundary: a spike
inside the test half leaks energy backwards into the train half.

Writes ica_and_edge_demo.png.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.preprocessing import ICA
from scipy.signal import butter, sosfiltfilt

SFREQ = 250.0
rng = np.random.default_rng(42)

# ------------------------------------------------------------------ Part A
N_SEC = 20
N_TIMES = int(N_SEC * SFREQ)
t = np.arange(N_TIMES) / SFREQ

s_brain1 = 10.0 * np.sin(2 * np.pi * 10.0 * t)
s_brain2 = 8.0 * np.sin(2 * np.pi * 16.0 * t)
s_brain3 = rng.normal(0.0, 5.0, size=N_TIMES)

# Blinks every 2.5 s, each a 180 uV Gaussian bump 80 ms wide.
s_blink = np.zeros(N_TIMES)
for center in np.arange(1.5, N_SEC, 2.5):
    s_blink += 180.0 * np.exp(-0.5 * ((t - center) / 0.08) ** 2)

S = np.vstack([s_brain1, s_brain2, s_brain3, s_blink])
mixing = np.array(
    [
        [0.5, 0.3, 0.2, 1.0],   # Fz, heavy blink
        [0.9, 0.2, 0.3, 0.3],   # C3
        [0.3, 0.8, 0.2, 0.2],   # Cz
        [0.2, 0.4, 0.9, 0.1],   # C4
    ]
)
eeg_volts = (mixing @ S) * 1e-6

CH_NAMES = ["Fz", "C3", "Cz", "C4"]
info = mne.create_info(CH_NAMES, sfreq=SFREQ, ch_types="eeg")
split = N_TIMES // 2

raw_train = mne.io.RawArray(eeg_volts[:, :split], info, verbose=False)
raw_test = mne.io.RawArray(eeg_volts[:, split:], info, verbose=False)

# ICA wants the slow stuff gone before it looks for independent components.
# High-pass at 1 Hz, on each half separately, before anything is fitted.
raw_train_hp = raw_train.copy().filter(l_freq=1.0, h_freq=None, verbose=False)
raw_test_hp = raw_test.copy().filter(l_freq=1.0, h_freq=None, verbose=False)

ica = ICA(n_components=4, random_state=42, max_iter="auto", verbose=False)
ica.fit(raw_train_hp, verbose=False)

sources_train = ica.get_sources(raw_train_hp).get_data()
corrs = [
    abs(np.corrcoef(sources_train[i], s_blink[:split])[0, 1])
    for i in range(4)
]
bad_ic = int(np.argmax(corrs))
ica.exclude = [bad_ic]

raw_test_clean = ica.apply(raw_test_hp.copy(), verbose=False)

corr_before = abs(np.corrcoef(raw_test_hp.get_data()[0], s_blink[split:])[0, 1])
corr_after = abs(np.corrcoef(raw_test_clean.get_data()[0], s_blink[split:])[0, 1])

print("Part A, train-only ICA")
print(f"  recording        {N_SEC} s at {SFREQ:.0f} Hz, 4 channels, {N_TIMES} samples")
print(f"  train half       samples 0 to {split - 1}")
print(f"  test half        samples {split} to {N_TIMES - 1}")
print(f"  correlations of each component with the true blink on TRAIN:")
for index, corr in enumerate(corrs):
    mark = "  <- excluded" if index == bad_ic else ""
    print(f"    IC{index}: {corr:.3f}{mark}")
print(f"  Fz blink correlation on TEST before: {corr_before:.3f}")
print(f"  Fz blink correlation on TEST after:  {corr_after:.3f}")
print("  The unmixing matrix was learned on the train half only. Applying it")
print("  to the test half is a matrix multiply, so no test data was used to")
print("  train anything.")
print()

# ------------------------------------------------------------------ Part B
sig = np.zeros(1000)
sig[505] = 100.0  # a single spike, inside the test half only

sos = butter(4, [4.0, 40.0], btype="bandpass", fs=SFREQ, output="sos")

leaked_full = sosfiltfilt(sos, sig)
leaked_into_train = float(np.max(np.abs(leaked_full[:500])))

clean_train = sosfiltfilt(sos, sig[:500])
clean_into_train = float(np.max(np.abs(clean_train)))

print("Part B, filter boundary leakage")
print("  Signal: 1000 zeros with a single 100 uV spike at sample 505.")
print("  The train half is samples 0 to 499 and contains no spike at all.")
print(f"  Filter the whole signal, then split:  max |train| = {leaked_into_train:.2f} uV")
print(f"  Split first, then filter train:       max |train| = {clean_into_train:.2f} uV")
print("  Every number in the train half should be zero. The first case has")
print("  energy that came from the test half, because the backward pass of")
print("  filtfilt walks right to left across the boundary.")
print()

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 1, figsize=(10, 7))

test_times = np.arange(split, N_TIMES) / SFREQ
axes[0].plot(test_times, raw_test.get_data()[0] * 1e6, alpha=0.5,
             label="before, with blink")
axes[0].plot(test_times, raw_test_clean.get_data()[0] * 1e6, linewidth=1.4,
             label=f"after, IC{bad_ic} removed")
axes[0].plot(test_times, s_blink[split:], "k--", linewidth=0.8, alpha=0.6,
             label="true blink source")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Fz amplitude (uV)")
axes[0].set_title("Part A, ICA fitted on the first half, applied to the second")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(True, alpha=0.3)

axes[1].plot(leaked_full[:500], label="filtered whole signal, then split")
axes[1].plot(clean_train, label="split first, then filtered")
axes[1].set_xlabel("Sample in the train half")
axes[1].set_ylabel("Amplitude (uV)")
axes[1].set_title("Part B, the backward pass carries test energy into train")
axes[1].legend(loc="upper left", fontsize=8)
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("ica_and_edge_demo.png", dpi=150)
plt.close(fig)
print("Wrote ica_and_edge_demo.png")
print()
print("Read the second panel carefully. The train half contains no spike, so")
print("the correct result is a flat line at zero. The leaky version is not")
print("flat near the boundary, and that is data from the test half.")
