"""Synthetic 6-channel EEG on a 10-20 cap, plus the channel layout."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np

mne.set_log_level("ERROR")

ch_names = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
sfreq = 250.0
duration_sec = 4.0
n_times = int(sfreq * duration_sec)
times = np.arange(n_times) / sfreq

rng = np.random.default_rng(42)
data_uv = np.zeros((len(ch_names), n_times))
for idx in range(len(ch_names)):
    alpha = 18.0 * np.sin(2 * np.pi * 10.0 * times + idx * 0.4)
    beta = 7.0 * np.sin(2 * np.pi * 20.0 * times + idx * 0.7)
    noise = rng.normal(0, 5.0, size=n_times)
    data_uv[idx] = alpha + beta + noise

info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))
raw = mne.io.RawArray(data_uv * 1e-6, info, verbose=False)

print(f"Channels: {len(raw.ch_names)}")
print(f"Sampling rate: {raw.info['sfreq']:.0f} Hz")
print(f"Samples: {raw.n_times}")
print(f"Duration: {raw.n_times / raw.info['sfreq']:.1f} s")
print(f"Peak amplitude: {np.max(np.abs(raw.get_data())) * 1e6:.1f} uV")
print()

for name in ch_names:
    channel = raw.get_data(picks=name)[0]
    print(f"  {name:<3} peak {np.max(np.abs(channel)) * 1e6:5.1f} uV")

fig_sensors = raw.plot_sensors(show_names=True, show=False)
fig_sensors.savefig("channels_layout.png", dpi=150, bbox_inches="tight")
plt.close(fig_sensors)

fig, ax = plt.subplots(figsize=(10, 5))
spacing_uv = 80.0
for idx, name in enumerate(ch_names):
    offset = (len(ch_names) - 1 - idx) * spacing_uv
    ax.plot(
        times, raw.get_data()[idx] * 1e6 + offset, linewidth=0.9, label=name
    )

yticks = [(len(ch_names) - 1 - idx) * spacing_uv for idx in range(len(ch_names))]
ax.set_yticks(yticks)
ax.set_yticklabels(ch_names)
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Channel (offset = 80 uV)")
ax.set_title("Synthetic 6-channel raw EEG at 250 Hz")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("raw_eeg_plot.png", dpi=150)
plt.close()

print()
print("Saved channels_layout.png and raw_eeg_plot.png")
