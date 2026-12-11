"""Exercises for Lecture L3.1: brain signals and EEG basics.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import mne
import numpy as np

mne.set_log_level("ERROR")


# ---------------------------------------------------------------- Exercise 1
def classify_hemisphere(ch_name):
    """Return "midline", "left", or "right" for a 10-20 channel name.

    "Cz" ends with z, so it is midline. Otherwise the trailing number decides:
    odd is left, even is right. "Fp1" is left, "O2" is right.
    """
    # TODO: implement this
    pass


# ---------------------------------------------------------------- Exercise 2
def nyquist_frequency(sfreq):
    """Return the highest frequency that `sfreq` can represent, as a float."""
    # TODO
    pass


def is_aliasing_safe(signal_freq, sfreq):
    """Return True only if `sfreq` is at least twice `signal_freq`."""
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 3
ch_names = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
sfreq = 250.0

# Create the MNE Info object for these channels at this sampling rate, then
# attach the standard 10-20 electrode positions to it.
info = None  # TODO


# ---------------------------------------------------------------- Exercise 4
# Four seconds of synthetic data in MICROVOLTS: 6 channels by 1000 samples.
rng = np.random.default_rng(42)
data_uv = rng.normal(0.0, 20.0, size=(len(ch_names), 1000))

# Convert to volts and wrap it in mne.io.RawArray(data_volts, info).
raw = None  # TODO


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    check(
        "1a left hemisphere channels",
        classify_hemisphere("C3") == "left"
        and classify_hemisphere("Fp1") == "left",
        f"expected left for C3 and Fp1, got "
        f"{classify_hemisphere('C3')!r} and {classify_hemisphere('Fp1')!r}",
    )
    check(
        "1b right hemisphere channels",
        classify_hemisphere("C4") == "right"
        and classify_hemisphere("O2") == "right",
        f"expected right for C4 and O2, got "
        f"{classify_hemisphere('C4')!r} and {classify_hemisphere('O2')!r}",
    )
    check(
        "1c midline channels",
        classify_hemisphere("Cz") == "midline"
        and classify_hemisphere("Pz") == "midline",
        f"expected midline for Cz and Pz, got "
        f"{classify_hemisphere('Cz')!r} and {classify_hemisphere('Pz')!r}",
    )

    nyquist = nyquist_frequency(250.0)
    check(
        "2a Nyquist frequency at 250 Hz",
        nyquist is not None and abs(nyquist - 125.0) < 1e-9,
        f"expected 125.0, got {nyquist!r}",
    )

    check(
        "2b aliasing check",
        is_aliasing_safe(40.0, 250.0) is True
        and is_aliasing_safe(60.0, 100.0) is False,
        f"expected True for 40 Hz at 250 Hz and False for 60 Hz at 100 Hz, got "
        f"{is_aliasing_safe(40.0, 250.0)!r} and {is_aliasing_safe(60.0, 100.0)!r}",
    )

    info_ok = (
        info is not None
        and list(getattr(info, "ch_names", [])) == ch_names
        and float(getattr(info, "get", lambda key, default: default)("sfreq", 0.0))
        == 250.0
    )
    check(
        "3a channel names and sampling rate",
        info_ok,
        f"expected {ch_names} at 250.0 Hz, got "
        f"{None if info is None else getattr(info, 'ch_names', 'no ch_names')!r}",
    )

    montage_ok = info is not None and info.get_montage() is not None
    check(
        "3b standard 10-20 positions attached",
        montage_ok,
        "call info.set_montage(mne.channels.make_standard_montage('standard_1020'))",
    )

    shape_ok = (
        raw is not None
        and getattr(raw, "n_times", None) == 1000
        and len(getattr(raw, "ch_names", [])) == 6
    )
    check(
        "4a RawArray holds 6 channels and 1000 samples",
        shape_ok,
        f"expected 6 channels and 1000 samples, got "
        f"{None if raw is None else (len(raw.ch_names), raw.n_times)!r}",
    )

    peak_uv = None
    if raw is not None:
        peak_uv = float(np.max(np.abs(raw.get_data()))) * 1e6
    check(
        "4b data is stored in volts",
        peak_uv is not None and 10.0 < peak_uv < 200.0,
        f"expected a peak of roughly 20 to 60 uV, got {peak_uv!r}. "
        f"Multiply the microvolt array by 1e-6 before RawArray",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.1 complete. Move on to L3.2.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
