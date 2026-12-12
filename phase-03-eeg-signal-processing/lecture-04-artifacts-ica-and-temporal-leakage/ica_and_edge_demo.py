"""Train-only ICA and the zero-phase filter boundary leak, on synthetic EEG.

Part A builds 20 s of four-channel EEG from four hidden sources: a 10 Hz rhythm, a
16 Hz rhythm, white noise, and 180 uV blinks every 2.5 s. ICA is fitted on the
first half only, the blink component is chosen by correlating every recovered
component with the true blink on that half, and the frozen ICA object is applied
to the second half.

Part B shows what ``sosfiltfilt`` does across a train and test boundary: a single
100 uV spike inside the test half shows up in the train half if the recording is
filtered before the split, and does not if the split comes first.

Writes ica_and_edge_demo.png and prints two short tables. Needs numpy, scipy,
matplotlib and mne. No dataset download and no network.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.preprocessing import ICA
from scipy.signal import butter, sosfiltfilt

SFREQ = 250.0
DURATION_S = 20.0
CH_NAMES = ["Fz", "C3", "Cz", "C4"]

rng = np.random.default_rng(42)
N_TIMES = int(DURATION_S * SFREQ)
SPLIT = N_TIMES // 2
times = np.arange(N_TIMES) / SFREQ

# ---------------------------------------------------------------- Part A data
# Four hidden sources, in microvolts, then mixed into four scalp channels.
s_mu = 10.0 * np.sin(2 * np.pi * 10.0 * times)
s_beta = 8.0 * np.sin(2 * np.pi * 16.0 * times)
s_noise = rng.normal(0.0, 5.0, size=N_TIMES)
s_blink = np.zeros(N_TIMES)
for center in np.arange(1.5, DURATION_S, 2.5):
    s_blink += 180.0 * np.exp(-0.5 * ((times - center) / 0.08) ** 2)
sources = np.vstack([s_mu, s_beta, s_noise, s_blink])

# Each electrode sees a weighted sum of the four sources. The blink weight is
# largest on the frontal channel, which is what a real montage does.
MIXING = np.array(
    [
        [0.5, 0.3, 0.2, 1.0],  # Fz, heavy blink contamination
        [0.9, 0.2, 0.3, 0.3],  # C3
        [0.3, 0.8, 0.2, 0.2],  # Cz
        [0.2, 0.4, 0.9, 0.1],  # C4
    ]
)
eeg_volts = (MIXING @ sources) * 1e-6

# ICA wants the slow drifts gone. High-pass at 1 Hz, each half on its own, so
# nothing in the test half can reach the train half before the split.
sos_highpass = butter(N=4, Wn=1.0, btype="highpass", fs=SFREQ, output="sos")
train_volts = sosfiltfilt(sos_highpass, eeg_volts[:, :SPLIT], axis=-1)
test_volts = sosfiltfilt(sos_highpass, eeg_volts[:, SPLIT:], axis=-1)

info = mne.create_info(CH_NAMES, sfreq=SFREQ, ch_types="eeg")
raw_train = mne.io.RawArray(train_volts, info, verbose=False)
raw_test = mne.io.RawArray(test_volts, info.copy(), verbose=False)

# Fit on the train half only. That is the whole point of the demo.
ica = ICA(n_components=4, random_state=42, max_iter="auto", verbose=False)
ica.fit(raw_train, verbose=False)

train_components = ica.get_sources(raw_train).get_data()
blink_ref_train = s_blink[:SPLIT]
correlations = [
    abs(np.corrcoef(component, blink_ref_train)[0, 1])
    for component in train_components
]
bad_ic = int(np.argmax(correlations))
ica.exclude = [bad_ic]

# Applying the frozen ICA is a matrix multiply, so no test data was used to fit
# anything. The copy protects the object the split produced.
raw_test_clean = ica.apply(raw_test.copy(), verbose=False)

blink_ref_test = s_blink[SPLIT:]
corr_before = abs(np.corrcoef(raw_test.get_data()[0], blink_ref_test)[0, 1])
corr_after = abs(np.corrcoef(raw_test_clean.get_data()[0], blink_ref_test)[0, 1])

print("Part A, ICA fitted on the train half only")
print(
    f"  Recording: {DURATION_S:.0f} s at {SFREQ:.0f} Hz, "
    f"{len(CH_NAMES)} channels, {N_TIMES} samples"
)
print(f"  ICA fitted on samples 0 to {SPLIT - 1}, applied to samples {SPLIT} to {N_TIMES - 1}")
print("  n_components=4, random_state=42, 1 Hz high-pass on each half first")
print()
print(f"  {'IC':<5} | correlation with the true blink on TRAIN")
print("  " + "-" * 5 + "-+-" + "-" * 38)
for index, correlation in enumerate(correlations):
    label = "IC" + str(index)
    mark = "  <- excluded" if index == bad_ic else ""
    print(f"  {label:<5} | {correlation:>38.3f}{mark}")
print()
print(f"  Fz blink correlation on TEST, before applying ICA: {corr_before:>6.3f}")
print(f"  Fz blink correlation on TEST, after applying ICA:  {corr_after:>6.3f}")
print()
print("  The largest train correlation is the blink component. It was chosen on")
print("  the train half alone, so the drop above is a test-set result and not a")
print("  fit to the data being scored.")

# ---------------------------------------------------------------- Part B data
sig = np.zeros(1000)
sig[505] = 100.0  # one spike, strictly inside the test half 500 to 999

sos_bandpass = butter(N=4, Wn=[4.0, 40.0], btype="bandpass", fs=SFREQ, output="sos")

# Leaky order: filter the whole recording, then split.
leaked_full = sosfiltfilt(sos_bandpass, sig)
leaked_max = float(np.max(np.abs(leaked_full[:500])))

# Correct order: split first, then filter the train half alone.
clean_train = sosfiltfilt(sos_bandpass, sig[:500])
clean_max = float(np.max(np.abs(clean_train)))

# How many train samples picked up at least 0.01 uV from a spike they never saw.
leak_span = int(np.count_nonzero(np.abs(leaked_full[:500]) > 0.01))

print()
print("Part B, one spike in the test half")
print("  Signal: 1000 zeros, with a single 100 uV spike at sample 505.")
print("  The train half is samples 0 to 499 and holds no spike at all.")
print()
print(f"  {'Order of operations':<35} | {'max |train| (uV)':>16}")
print("  " + "-" * 35 + "-+-" + "-" * 16)
print(f"  {'filter whole recording, then split':<35} | {leaked_max:>16.2f}")
print(f"  {'split first, then filter train half':<35} | {clean_max:>16.2f}")
print()
print(f"  The leaked train half has {leak_span} samples above 0.01 uV that came from")
print("  a spike it never contained. Split first and the train half is exactly")
print("  zero. That is the rule, and it applies at every run and subject boundary")
print("  a decoder sees, not only at the one in the figure.")

# -------------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 1, figsize=(10, 7))

test_seconds = np.arange(SPLIT, N_TIMES) / SFREQ
axes[0].plot(test_seconds, raw_test.get_data()[0] * 1e6, alpha=0.5,
             label="test half, before ICA")
axes[0].plot(test_seconds, raw_test_clean.get_data()[0] * 1e6, linewidth=1.4,
             label=f"test half, after removing IC{bad_ic}")
axes[0].plot(test_seconds, blink_ref_test, "k--", linewidth=0.8, alpha=0.6,
             label="true blink source")
axes[0].set_xlabel("Time in the recording (s)")
axes[0].set_ylabel("Fz amplitude (uV)")
axes[0].set_title("Part A, ICA fitted on the first half, applied to the second")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(True, alpha=0.3)

axes[1].plot(np.arange(500), leaked_full[:500],
             label="filter whole recording, then split")
axes[1].plot(np.arange(500), clean_train, linewidth=1.4,
             label="split first, then filter train half")
axes[1].axvline(499, color="k", linestyle=":", alpha=0.6)
axes[1].set_xlabel("Sample in the train half")
axes[1].set_ylabel("Amplitude (uV)")
axes[1].set_title("Part B, the backward pass walks test energy into the train half")
axes[1].legend(loc="upper left", fontsize=8)
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("ica_and_edge_demo.png", dpi=150)
plt.close(fig)
print()
print("Wrote ica_and_edge_demo.png")
print()
print("Read the bottom panel first. The train half contains no spike, so the")
print("correct curve is the flat line at zero and the leaky curve is not flat")
print("near the boundary. The top panel is the same idea in the other direction:")
print("the blink is still there, the component was removed, and only the train")
print("half was ever used to find it.")
