"""Target versus standard ERPs from synthetic epochs, the MNE workflow end to end.

Builds 90 s of four-channel EEG at 250 Hz, places 40 events 2 s apart (20 target,
20 standard), injects a 15 uV P300 at 300 ms on Pz for the target trials, and
corrupts two trials with a 260 uV spike so that peak-to-peak rejection has
something to drop.

Then slices -0.2 s to 0.8 s with mne.Epochs, corrects to a (-0.2, 0.0) baseline,
rejects at 150 uV peak-to-peak, prints a small table of kept trials and Pz
amplitudes at 300 ms, and writes erp_comparison.png.

Needs numpy, matplotlib and mne. No dataset download and no network.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np

SFREQ = 250.0
CH_NAMES = ["Fz", "Cz", "Pz", "Oz"]
EVENT_ID = {"target": 1, "standard": 2}
P300_UV = 15.0
NOISE_UV = 12.0
REJECT_UV = 150.0

rng = np.random.default_rng(42)

# --------------------------------------------------------------- synthetic raw
n_times = int(90.0 * SFREQ)
data = rng.normal(0.0, NOISE_UV * 1e-6, size=(len(CH_NAMES), n_times))

# 40 events, 2 s apart, alternating target and standard.
event_samples = np.arange(500, 500 + 40 * 500, 500)
event_codes = np.array([1 if index % 2 == 0 else 2 for index in range(40)])
events = np.column_stack([event_samples, np.zeros(40, dtype=int), event_codes])

# A 15 uV Gaussian bump, 50 ms wide, centred on +300 ms, on Pz for targets only.
t_kernel = np.arange(-50, 200) / SFREQ
p300_wave = P300_UV * 1e-6 * np.exp(-0.5 * ((t_kernel - 0.30) / 0.05) ** 2)
for sample, _, code in events:
    if code == EVENT_ID["target"]:
        data[2, sample - 50 : sample + 200] += p300_wave

# Two corrupt trials, one target and one standard, each with a 260 uV spike.
data[0, events[3, 0] + 50] += 260e-6
data[1, events[12, 0] + 80] -= 260e-6

info = mne.create_info(CH_NAMES, sfreq=SFREQ, ch_types="eeg")
raw = mne.io.RawArray(data.copy(), info, verbose=False)

# --------------------------------------------------- epochs, baseline, reject
epochs = mne.Epochs(
    raw,
    events=events,
    event_id=EVENT_ID,
    tmin=-0.2,
    tmax=0.8,
    baseline=(-0.2, 0.0),
    reject=dict(eeg=REJECT_UV * 1e-6),
    preload=True,
    verbose=False,
)

X = epochs.get_data()
y = epochs.events[:, -1]

evoked_target = epochs["target"].average()
evoked_standard = epochs["standard"].average()

pz = CH_NAMES.index("Pz")
t_index = int(np.argmin(np.abs(evoked_target.times - 0.30)))
target_uv = float(evoked_target.data[pz, t_index] * 1e6)
standard_uv = float(evoked_standard.data[pz, t_index] * 1e6)

kept_targets = len(epochs["target"])
kept_standards = len(epochs["standard"])
noise_floor_uv = NOISE_UV / np.sqrt(kept_targets)

print(f"Recording: 90 s at {SFREQ:.0f} Hz, {len(CH_NAMES)} channels, {n_times} samples")
print("Events: 40, 2 s apart, alternating target and standard")
print()
print(f"Epochs: {len(events)} events, {len(epochs)} kept, {len(events) - len(epochs)} rejected")
print(f"  tmin -0.2 s, tmax 0.8 s, {X.shape[-1]} samples per epoch")
print(f"  baseline -0.2 to 0.0 s, reject {REJECT_UV:.0f} uV peak-to-peak")
print(f"  X shape {X.shape}, y shape {y.shape}")
print()
print(f"  {'Condition':<10} | {'Kept':>5} | {'Pz at 300 ms (uV)':>18}")
print("  " + "-" * 10 + "-+-" + "-" * 5 + "-+-" + "-" * 18)
print(f"  {'target':<10} | {kept_targets:>5} | {target_uv:>18.2f}")
print(f"  {'standard':<10} | {kept_standards:>5} | {standard_uv:>18.2f}")
print()
print(f"  target minus standard at 300 ms: {target_uv - standard_uv:>6.2f} uV")

peak_index = int(np.argmax(evoked_target.data[pz]))
print(
    f"  Pz peak of the target ERP: {evoked_target.data[pz, peak_index] * 1e6:>5.2f} uV"
    f" at {evoked_target.times[peak_index] * 1000:>4.0f} ms"
)
print()
print(f"  {NOISE_UV:.0f} uV of background noise per trial, {kept_targets} trials averaged,")
print(f"  so the average carries about {noise_floor_uv:.2f} uV of noise. The 15 uV")
print("  injection is what survives the average, which is the whole point of ERP")
print("  averaging: the signal adds up, the noise shrinks by 1 / sqrt(N).")

# -------------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 1, figsize=(10, 7))

ms = evoked_target.times * 1000.0
axes[0].plot(ms, evoked_target.data[pz] * 1e6, linewidth=1.8,
             label="target, with P300")
axes[0].plot(ms, evoked_standard.data[pz] * 1e6, linewidth=1.8,
             linestyle="--", label="standard")
axes[0].axvline(0.0, color="k", linestyle=":", alpha=0.6, label="stimulus onset")
axes[0].axhline(0.0, color="gray", linewidth=0.8, alpha=0.5)
axes[0].set_xlabel("Time from stimulus (ms)")
axes[0].set_ylabel("Pz amplitude (uV)")
axes[0].set_title("Pz, target versus standard, after baseline and rejection")
axes[0].legend(loc="upper left", fontsize=8)
axes[0].grid(True, alpha=0.3)

offsets = np.arange(len(CH_NAMES))
axes[1].bar(offsets - 0.2, evoked_target.data[:, t_index] * 1e6, width=0.4,
            label="target")
axes[1].bar(offsets + 0.2, evoked_standard.data[:, t_index] * 1e6, width=0.4,
            label="standard")
axes[1].set_xticks(offsets)
axes[1].set_xticklabels(CH_NAMES)
axes[1].axhline(0.0, color="gray", linewidth=0.8, alpha=0.5)
axes[1].set_ylabel("Amplitude at 300 ms (uV)")
axes[1].set_title("The P300 was injected on Pz, so that is where the difference lives")
axes[1].legend(fontsize=8)
axes[1].grid(True, axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig("erp_comparison.png", dpi=150)
plt.close(fig)
print()
print("Wrote erp_comparison.png")
print()
print("Read the table and the top panel together. The two conditions differ by")
print("one injected bump on one channel, and after rejection and baseline it is")
print("still there at 300 ms on Pz. That is the recipe every ERP study uses, and")
print("the same epochs are what Phase 4 turns into features.")
