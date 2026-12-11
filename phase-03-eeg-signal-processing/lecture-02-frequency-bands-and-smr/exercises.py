"""Exercises for Lecture L3.2: frequency bands and the sensorimotor rhythm.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import numpy as np
from scipy.signal import welch


# ---------------------------------------------------------------- Exercise 1
def classify_band(freq_hz):
    """Return the EEG band for a frequency in Hz.

    below 4    -> "delta"
    below 8    -> "theta"
    up to 12   -> "alpha"
    up to 30   -> "beta"
    above 30   -> "gamma"
    """
    # TODO: implement the five cases
    pass


# ---------------------------------------------------------------- Exercise 2
def expected_erd_channel(imagined_hand):
    """Return the channel with the strongest power drop.

    "right" -> "C3", "left" -> "C4", "foot" -> "Cz".
    The hand is opposite the hemisphere, the foot sits on the midline.
    """
    # TODO: map the hand to a channel
    pass


# ---------------------------------------------------------------- Exercise 3
def compute_band_power(signal, sfreq, fmin, fmax):
    """Return integrated power between fmin and fmax.

    Use welch(signal, fs=sfreq, nperseg=int(sfreq * 2)), keep the bins inside
    the band, and integrate with np.trapezoid.
    """
    # TODO: periodogram, mask, integrate
    pass


# ---------------------------------------------------------------- Exercise 4
def compute_erd_percent(rest_power, task_power):
    """Return ((task - rest) / rest) * 100 as a float.

    Negative means the power dropped, which is ERD. Positive means it rose.
    """
    # TODO: one line of arithmetic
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

    low = [classify_band(2.0), classify_band(6.0)]
    check(
        "1a delta and theta",
        low == ["delta", "theta"],
        f"expected ['delta', 'theta'] for 2 and 6 Hz, got {low!r}",
    )

    middle = [classify_band(10.0), classify_band(20.0)]
    check(
        "1b alpha and beta",
        middle == ["alpha", "beta"],
        f"expected ['alpha', 'beta'] for 10 and 20 Hz, got {middle!r}",
    )

    edges = [classify_band(4.0), classify_band(12.0), classify_band(40.0)]
    check(
        "1c band edges",
        edges == ["theta", "alpha", "gamma"],
        f"expected ['theta', 'alpha', 'gamma'] for 4, 12 and 40 Hz, got {edges!r}",
    )

    mapping = [
        expected_erd_channel("right"),
        expected_erd_channel("left"),
        expected_erd_channel("foot"),
    ]
    check(
        "2 contralateral rule",
        mapping == ["C3", "C4", "Cz"],
        f"expected ['C3', 'C4', 'Cz'], got {mapping!r}",
    )

    sfreq = 250.0
    times = np.arange(int(4 * sfreq)) / sfreq
    rest_signal = 20.0 * np.sin(2 * np.pi * 10.0 * times)
    task_signal = 10.0 * np.sin(2 * np.pi * 10.0 * times)

    mu_power = beta_power = None
    power_error = None
    try:
        mu_power = compute_band_power(rest_signal, sfreq, 8.0, 12.0)
        beta_power = compute_band_power(rest_signal, sfreq, 13.0, 30.0)
    except Exception as exc:
        power_error = f"{type(exc).__name__}: {exc}"

    check(
        "3a a 10 Hz rhythm lands in the mu band",
        mu_power is not None and mu_power > 100.0,
        f"expected mu power above 100, got {mu_power!r}"
        + (f" (error: {power_error})" if power_error else ""),
    )
    check(
        "3b no power leaks into the beta band",
        beta_power is not None and beta_power < 1.0,
        f"expected beta power below 1, got {beta_power!r}",
    )

    erd = None
    ers = None
    erd_error = None
    try:
        task_power = compute_band_power(task_signal, sfreq, 8.0, 12.0)
        erd = compute_erd_percent(mu_power, task_power)
        ers = compute_erd_percent(mu_power, mu_power * 2.0)
    except Exception as exc:
        erd_error = f"{type(exc).__name__}: {exc}"

    check(
        "4a halving the amplitude is about minus 75 percent",
        erd is not None and abs(erd + 75.0) < 1.0,
        f"expected about -75.0, got {erd!r}"
        + (f" (error: {erd_error})" if erd_error else ""),
    )
    check(
        "4b doubling the power is plus 100 percent",
        ers is not None and abs(ers - 100.0) < 1e-6,
        f"expected exactly 100.0, got {ers!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.2 complete. L3.3 on artifacts comes next.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
