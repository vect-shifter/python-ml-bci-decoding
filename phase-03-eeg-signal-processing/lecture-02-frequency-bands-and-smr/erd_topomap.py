"""Mu-band ERD for simulated right-hand motor imagery, drawn on a scalp map."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import welch

mne.set_log_level("ERROR")

ch_names = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4"]
sfreq = 250.0
n_times = int(4.0 * sfreq)
times = np.arange(n_times) / sfreq
rng = np.random.default_rng(42)


def make_eeg(mu_amps):
    """Nine channels, each a 10 Hz rhythm at the given amplitude plus noise."""
    data = np.zeros((len(ch_names), n_times))
    for index, amplitude in enumerate(mu_amps):
        phase = rng.uniform(0, 2 * np.pi)
        mu = amplitude * np.sin(2 * np.pi * 10.0 * times + phase)
        noise = rng.normal(0.0, 4.0, size=n_times)
        data[index] = mu + noise
    return data


def band_power(signal, fs, fmin=8.0, fmax=12.0):
    """Integrated power between fmin and fmax, from a Welch periodogram."""
    freqs, psd = welch(signal, fs=fs, nperseg=int(fs * 2))
    mask = (freqs >= fmin) & (freqs <= fmax)
    return float(np.trapezoid(psd[mask], freqs[mask]))


# Rest: a strong 10 Hz rhythm over the sensorimotor channels.
rest_amps = [10, 10, 10, 20, 18, 20, 12, 12, 12]
# Right-hand imagery: the rhythm over the left motor cortex drops.
task_amps = [8, 10, 10, 10, 17, 20, 10, 12, 12]

rest_eeg = make_eeg(rest_amps)
task_eeg = make_eeg(task_amps)

erd_pct = np.zeros(len(ch_names))
for index in range(len(ch_names)):
    p_rest = band_power(rest_eeg[index], sfreq)
    p_task = band_power(task_eeg[index], sfreq)
    erd_pct[index] = ((p_task - p_rest) / p_rest) * 100.0

print("Mu band power, 8 to 12 Hz, rest versus right-hand imagery")
print(f"{'channel':>7} | {'rest':>8} | {'task':>8} | {'ERD %':>7}")
print("-" * 38)
for index, name in enumerate(ch_names):
    p_rest = band_power(rest_eeg[index], sfreq)
    p_task = band_power(task_eeg[index], sfreq)
    print(
        f"{name:>7} | {p_rest:>8.1f} | {p_task:>8.1f} | {erd_pct[index]:>+7.1f}"
    )

info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))

fig, ax = plt.subplots(figsize=(5, 4.5))
image, _ = mne.viz.plot_topomap(
    erd_pct, info, axes=ax, show=False, vlim=(-80, 20), cmap="RdBu_r"
)
colorbar = plt.colorbar(image, ax=ax, shrink=0.8)
colorbar.set_label("Mu band ERD / ERS (%)")
ax.set_title("Right-hand imagery: Mu ERD, 8 to 12 Hz")
plt.tight_layout()
plt.savefig("erd_topomap.png", dpi=150)
plt.close()

strongest = ch_names[int(np.argmin(erd_pct))]
print()
print(f"Strongest drop: {strongest} at {np.min(erd_pct):+.1f} percent")
print(f"Contralateral side of a right-hand movement: C3 (left hemisphere)")
print("Saved erd_topomap.png")
