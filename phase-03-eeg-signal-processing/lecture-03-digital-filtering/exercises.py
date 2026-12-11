"""Exercises for Lecture L3.3: digital filtering.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import mne
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch


# ---------------------------------------------------------------- Exercise 1
def bandpass_filter(data, sfreq, l_freq=4.0, h_freq=40.0, order=4):
    """Zero-phase Butterworth band-pass along the last axis.

    Design with ``butter(..., output="sos")`` and apply with ``sosfiltfilt``.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 2
def notch_filter(data, sfreq, notch_freq=50.0, q=30.0):
    """Zero-phase IIR notch along the last axis.

    Design with ``iirnotch`` and apply with ``filtfilt``.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 3
def clean_eeg_signal(data, sfreq):
    """Band-pass 4 to 40 Hz, then notch 50 Hz. Return the cleaned signal."""
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 4
def filter_mne_raw(raw):
    """Return a filtered copy of an MNE Raw object.

    Copy first, then band-pass 4 to 40 Hz, then notch 50 Hz. The input object
    must come back unchanged.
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

    def power_at(sig, sfreq, target_hz, tol=1.5):
        freqs, psd = welch(sig, fs=sfreq, nperseg=int(sfreq * 2))
        mask = (freqs >= target_hz - tol) & (freqs <= target_hz + tol)
        return float(np.trapezoid(psd[mask], freqs[mask]))

    sfreq = 250.0
    t = np.arange(int(4.0 * sfreq)) / sfreq
    drift = 80.0 * np.sin(2 * np.pi * 1.0 * t)
    mu = 15.0 * np.sin(2 * np.pi * 10.0 * t)
    hum = 35.0 * np.sin(2 * np.pi * 50.0 * t)
    raw_sig = drift + mu + hum

    drift_raw = power_at(raw_sig, sfreq, 1.0)
    mu_raw = power_at(raw_sig, sfreq, 10.0)
    hum_raw = power_at(raw_sig, sfreq, 50.0)

    # ------------------------------------------------------------ exercise 1
    bp = None
    bp_error = None
    try:
        bp = bandpass_filter(raw_sig, sfreq, 4.0, 40.0)
    except Exception as exc:
        bp_error = f"{type(exc).__name__}: {exc}"

    check(
        "1a the band-pass returns an array of the same shape",
        bp is not None and np.shape(bp) == raw_sig.shape,
        f"expected shape {raw_sig.shape}, got {np.shape(bp)}"
        + (f" (error: {bp_error})" if bp_error else ""),
    )

    drift_gone = bp is not None and power_at(bp, sfreq, 1.0) < 0.05 * drift_raw
    check(
        "1b the band-pass removes the 1 Hz drift",
        drift_gone,
        "more than 5 percent of the 1 Hz power survived. The high-pass corner "
        "is 4 Hz.",
    )

    mu_kept = bp is not None and power_at(bp, sfreq, 10.0) > 0.80 * mu_raw
    check(
        "1c the band-pass keeps the 10 Hz mu rhythm",
        mu_kept,
        "less than 80 percent of the 10 Hz power survived. Check that you used "
        "4 and 40 as the band edges, in that order.",
    )

    # ------------------------------------------------------------ exercise 2
    notched = None
    notch_error = None
    try:
        notched = notch_filter(raw_sig, sfreq, 50.0)
    except Exception as exc:
        notch_error = f"{type(exc).__name__}: {exc}"

    check(
        "2a the notch returns an array of the same shape",
        notched is not None and np.shape(notched) == raw_sig.shape,
        f"expected shape {raw_sig.shape}, got {np.shape(notched)}"
        + (f" (error: {notch_error})" if notch_error else ""),
    )

    hum_gone = notched is not None and power_at(notched, sfreq, 50.0) < 0.05 * hum_raw
    check(
        "2b the notch removes the 50 Hz hum",
        hum_gone,
        "more than 5 percent of the 50 Hz power survived. Check the notch "
        "frequency and that you applied filtfilt with axis=-1.",
    )

    # ------------------------------------------------------------ exercise 3
    cleaned = None
    clean_error = None
    try:
        cleaned = clean_eeg_signal(raw_sig, sfreq)
    except Exception as exc:
        clean_error = f"{type(exc).__name__}: {exc}"

    check(
        "3a the pipeline returns something with the right shape",
        cleaned is not None and np.shape(cleaned) == raw_sig.shape,
        f"expected shape {raw_sig.shape}, got {np.shape(cleaned)}"
        + (f" (error: {clean_error})" if clean_error else ""),
    )

    both_gone = (
        cleaned is not None
        and power_at(cleaned, sfreq, 1.0) < 0.05 * drift_raw
        and power_at(cleaned, sfreq, 50.0) < 0.05 * hum_raw
    )
    check(
        "3b the pipeline removes both the drift and the hum",
        both_gone,
        "one of the two still has more than 5 percent of its power. Band-pass "
        "first, then notch.",
    )

    clean_mu_ok = cleaned is not None and power_at(cleaned, sfreq, 10.0) > 0.80 * mu_raw
    check(
        "3c the pipeline keeps the 10 Hz mu rhythm",
        clean_mu_ok,
        "the 10 Hz power dropped below 80 percent. A band-pass followed by a "
        "50 Hz notch should leave it almost untouched.",
    )

    # ------------------------------------------------------------ exercise 4
    info = mne.create_info(ch_names=["C3", "Cz", "C4"], sfreq=sfreq, ch_types="eeg")
    raw_mne = mne.io.RawArray(np.tile(raw_sig * 1e-6, (3, 1)), info, verbose=False)
    snapshot = raw_mne.get_data().copy()

    raw_filt = None
    raw_error = None
    try:
        raw_filt = filter_mne_raw(raw_mne)
    except Exception as exc:
        raw_error = f"{type(exc).__name__}: {exc}"

    check(
        "4a a new Raw object comes back",
        raw_filt is not None and raw_filt is not raw_mne,
        "expected a filtered copy, got the input object or None"
        + (f" (error: {raw_error})" if raw_error else ""),
    )

    unchanged = (
        raw_filt is not None and raw_filt is not raw_mne
        and np.allclose(raw_mne.get_data(), snapshot)
    )
    check(
        "4b the input Raw object is unchanged",
        unchanged,
        "the original data moved. Call raw.copy() before filtering, because "
        "MNE filters in place.",
    )

    out_hum_ok = (
        raw_filt is not None
        and power_at(raw_filt.get_data()[0] * 1e6, sfreq, 50.0) < 1.0
    )
    check(
        "4c the returned Raw has no 50 Hz hum",
        out_hum_ok,
        "the 50 Hz power in the filtered output is 1 or more. MNE stores volts, "
        "so multiply by 1e6 before comparing power.",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.3 complete. Move on to L3.4.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
