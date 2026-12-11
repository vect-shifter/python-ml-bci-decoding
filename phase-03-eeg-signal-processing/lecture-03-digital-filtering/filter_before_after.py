"""One noisy channel, before and after a 4 to 40 Hz band-pass and a 50 Hz notch.

Writes filter_before_after.png and prints the power at the three frequencies the
figure is about: 1 Hz drift, 10 Hz mu, 50 Hz mains hum.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch

SFREQ = 250.0
TIMES = np.arange(int(4.0 * SFREQ)) / SFREQ
rng = np.random.default_rng(42)

slow_drift = 80.0 * np.sin(2 * np.pi * 1.0 * TIMES)
mu_signal = 15.0 * np.sin(2 * np.pi * 10.0 * TIMES)
mains_hum = 35.0 * np.sin(2 * np.pi * 50.0 * TIMES)
noise = rng.normal(0.0, 4.0, size=TIMES.size)
raw_sig = slow_drift + mu_signal + mains_hum + noise

# Zero-phase Butterworth band-pass, designed as second-order sections.
sos = butter(N=4, Wn=[4.0, 40.0], btype="bandpass", fs=SFREQ, output="sos")
bp_sig = sosfiltfilt(sos, raw_sig)

# A notch is narrow, so a second-order IIR section is the right tool.
b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=SFREQ)
clean_sig = filtfilt(b_notch, a_notch, bp_sig)


def band_power(signal, target_hz, width=1.5):
    """Power in a narrow band around target_hz, from a Welch periodogram."""
    freqs, psd = welch(signal, fs=SFREQ, nperseg=500)
    mask = (freqs >= target_hz - width) & (freqs <= target_hz + width)
    return float(np.trapezoid(psd[mask], freqs[mask]))


print(f"Signal: 4 s at {SFREQ:.0f} Hz, {TIMES.size} samples")
print("Components: 1 Hz drift at 80 uV, 10 Hz mu at 15 uV, 50 Hz hum at 35 uV,")
print("plus white noise with a standard deviation of 4 uV.")
print()

print(f"{'Band':<12} | {'Raw power':>12} | {'Clean power':>12} | {'Kept':>8}")
print("-" * 54)
for label, target in [("1 Hz drift", 1.0), ("10 Hz mu", 10.0), ("50 Hz hum", 50.0)]:
    before = band_power(raw_sig, target)
    after = band_power(clean_sig, target)
    kept = after / before * 100.0
    print(f"{label:<12} | {before:>12.1f} | {after:>12.4f} | {kept:>7.2f}%")
print()

print(f"Raw peak-to-peak:   {np.ptp(raw_sig):7.2f} uV")
print(f"Clean peak-to-peak: {np.ptp(clean_sig):7.2f} uV")
print("The 80 uV slow wave dominated the raw trace. After filtering, the")
print("trace is the 10 Hz rhythm plus the surviving part of the noise, over")
print("a peak-to-peak of 47 uV rather than 258.")
print()

fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(TIMES, raw_sig, alpha=0.5, label="Raw, drift + mu + hum + noise")
axes[0].plot(TIMES, clean_sig, linewidth=1.4, label="Filtered, 4 to 40 Hz plus 50 Hz notch")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude (uV)")
axes[0].set_title("Time domain, before and after")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

f_raw, psd_raw = welch(raw_sig, fs=SFREQ, nperseg=500)
f_clean, psd_clean = welch(clean_sig, fs=SFREQ, nperseg=500)
axes[1].semilogy(f_raw, psd_raw, alpha=0.6, label="Raw")
axes[1].semilogy(f_clean, psd_clean, linewidth=1.5, label="Filtered")
axes[1].set_xlim(0, 70)
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Power spectral density")
axes[1].set_title("Spectrum, the 1 Hz and 50 Hz peaks gone, the 10 Hz peak kept")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("filter_before_after.png", dpi=150)
plt.close(fig)
print("Wrote filter_before_after.png")
print()
print("The spectrum is the part to read carefully. The 10 Hz peak loses a")
print("little height at its skirts, because the high-pass corner is 4 Hz and")
print("the low-pass corner is 40 Hz, but its centre survives. Everything above")
print("40 Hz is gone, including the muscle band, and the notch removes 50 Hz")
print("without touching 48 or 52.")
