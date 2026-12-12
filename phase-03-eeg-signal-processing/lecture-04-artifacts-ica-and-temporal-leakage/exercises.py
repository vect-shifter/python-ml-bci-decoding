"""Exercises for Lecture L3.4: artifacts, ICA and temporal leakage.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import mne
import numpy as np
from mne.preprocessing import ICA
from scipy.signal import butter, sosfiltfilt


# ---------------------------------------------------------------- Exercise 1
def classify_artifacts():
    """Label the three artifact signatures as ``"EOG"``, ``"EMG"`` or ``"ECG"``.

    Return a dict with exactly these keys:

        "large_slow_frontal"
            Large 1 to 5 Hz deflections of 100 to 300 uV, strongest on the
            frontal electrodes Fp1, Fp2 and Fz.
        "broadband_high"
            Broadband bursts above 20 Hz, arriving while the subject clenches
            the jaw, strongest at T7, T8, F7 and F8.
        "periodic_sharp"
            Regular sharp pulses at about 1 Hz, the QRS complex, visible on
            nearly every channel at the same instant.

    Replace each ``None`` below.
    """
    return {
        "large_slow_frontal": None,  # TODO
        "broadband_high": None,  # TODO
        "periodic_sharp": None,  # TODO
    }


# ---------------------------------------------------------------- Exercise 2
def measure_filter_leakage(sfreq=250.0):
    """Measure how far a spike in the test half reaches back into the train half.

    Build ``sig``: 1000 zeros with ``sig[505] = 100.0``. The train half is
    samples 0 to 499 and the test half is 500 to 999, so the spike sits inside
    the test half only. Design a 4th-order 4 to 40 Hz Butterworth band-pass as
    second-order sections.

    Return ``(leaked_max, clean_max)``, both floats:

    ``leaked_max``
        filter the whole 1000 samples first, then take
        ``max(abs(filtered[:500]))``.
    ``clean_max``
        split first, filter ``sig[:500]`` on its own, then take
        ``max(abs(filtered_train))``.

    The second number is zero because the train half is all zeros. The first
    one is not zero, and that difference is the leak.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 3
def train_only_ica_clean(raw_train, raw_test, blink_ref_train):
    """Remove the blink from ``raw_test`` without fitting anything on it.

    Steps, in this order:

    1. Fit ``ICA(n_components=4, random_state=42, max_iter="auto")`` on
       ``raw_train`` only.
    2. Read the recovered train components with
       ``ica.get_sources(raw_train).get_data()``.
    3. Pick the component index with the largest absolute Pearson correlation
       against ``blink_ref_train``, using ``abs(np.corrcoef(...)[0, 1])``.
    4. Set ``ica.exclude = [bad_ic]``.
    5. Return ``(bad_ic, ica.apply(raw_test.copy(), verbose=False))``.

    ``raw_test`` must come back unchanged: MNE applies in place, so the copy is
    not optional. The synthetic data here has no slow drift, so no extra
    high-pass is needed before fitting; on real data high-pass at 1 Hz first.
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

    # ------------------------------------------------------------ exercise 1
    labels = None
    label_error = None
    try:
        labels = classify_artifacts()
    except Exception as exc:
        label_error = f"{type(exc).__name__}: {exc}"

    def labelled(key):
        return labels.get(key) if isinstance(labels, dict) else None

    def label_hint(expected, source):
        return f"expected {expected!r} for {source}" + (
            f" (error: {label_error})" if label_error else ""
        )

    check(
        "1a the large slow frontal deflection is EOG",
        labelled("large_slow_frontal") == "EOG",
        label_hint("EOG", "a 1 to 5 Hz, 100 to 300 uV deflection on Fp1 and Fp2"),
    )
    check(
        "1b the broadband high-frequency burst is EMG",
        labelled("broadband_high") == "EMG",
        label_hint("EMG", "muscle bursts above 20 Hz at the temporal edges"),
    )
    check(
        "1c the regular sharp pulse is ECG",
        labelled("periodic_sharp") == "ECG",
        label_hint("ECG", "a ~1 Hz QRS pulse on every channel at once"),
    )

    # ------------------------------------------------------------ exercise 2
    measured = None
    measure_error = None
    try:
        measured = measure_filter_leakage(sfreq=250.0)
    except Exception as exc:
        measure_error = f"{type(exc).__name__}: {exc}"

    pair_ok = isinstance(measured, tuple) and len(measured) == 2
    leaked_max = None
    clean_max = None
    if pair_ok:
        try:
            leaked_max = float(measured[0])
            clean_max = float(measured[1])
        except (TypeError, ValueError):
            pair_ok = False

    check(
        "2a the measurement returns a (leaked_max, clean_max) pair",
        pair_ok,
        "return two floats, e.g. return leaked_max, clean_max"
        + (f" (error: {measure_error})" if measure_error else ""),
    )
    check(
        "2b filtering before the split leaks more than 1 uV into the train half",
        leaked_max is not None and leaked_max > 1.0,
        "the leaked value is at or below 1 uV, so nothing crossed the boundary. "
        "Filter the whole sig first, then slice off the train half.",
    )
    check(
        "2c filtering after the split leaves the train half at exactly zero",
        clean_max is not None and clean_max < 1e-9,
        "the train half is all zeros, so filtfilt of it is identically zero. A "
        "non-zero value means you filtered sig instead of sig[:500].",
    )

    # ------------------------------------------------------------ exercise 3
    sfreq = 250.0
    n_times = int(20.0 * sfreq)
    t = np.arange(n_times) / sfreq
    rng = np.random.default_rng(42)
    s_brain1 = 10.0 * np.sin(2 * np.pi * 10.0 * t)
    s_brain2 = 8.0 * np.sin(2 * np.pi * 16.0 * t)
    s_brain3 = rng.normal(0.0, 5.0, size=n_times)
    s_blink = np.zeros(n_times)
    for center in np.arange(1.5, 20.0, 2.5):
        s_blink += 180.0 * np.exp(-0.5 * ((t - center) / 0.08) ** 2)

    sources = np.vstack([s_brain1, s_brain2, s_brain3, s_blink])
    mixing = np.array(
        [
            [0.5, 0.3, 0.2, 1.0],
            [0.9, 0.2, 0.3, 0.3],
            [0.3, 0.8, 0.2, 0.2],
            [0.2, 0.4, 0.9, 0.1],
        ]
    )
    eeg_volts = (mixing @ sources) * 1e-6
    info = mne.create_info(["Fz", "C3", "Cz", "C4"], sfreq=sfreq, ch_types="eeg")
    split = n_times // 2
    raw_train = mne.io.RawArray(eeg_volts[:, :split], info, verbose=False)
    raw_test = mne.io.RawArray(eeg_volts[:, split:], info.copy(), verbose=False)
    snapshot = raw_test.get_data().copy()

    out = None
    ica_error = None
    try:
        out = train_only_ica_clean(raw_train, raw_test, s_blink[:split])
    except Exception as exc:
        ica_error = f"{type(exc).__name__}: {exc}"

    returned = None
    bad_ic = None
    cleaned = None
    if isinstance(out, tuple) and len(out) == 2:
        bad_ic, cleaned = out
        returned = out
    suffix = f" (error: {ica_error})" if ica_error else ""

    index_ok = (
        isinstance(bad_ic, (int, np.integer))
        and 0 <= int(bad_ic) < 4
    )
    shape_ok = (
        cleaned is not None
        and np.shape(cleaned.get_data()) == np.shape(snapshot)
    )
    check(
        "3a a component index and a cleaned test Raw come back",
        returned is not None and index_ok and shape_ok,
        "return (bad_ic, raw_test_clean) with bad_ic an int between 0 and 3 "
        "and the cleaned object the shape of raw_test" + suffix,
    )
    check(
        "3b the test Raw was not modified in place",
        cleaned is not None and np.allclose(raw_test.get_data(), snapshot),
        "the caller's raw_test changed. ica.apply() works in place, so pass "
        "raw_test.copy() to it." + suffix,
    )

    before = None
    after = None
    if cleaned is not None:
        before = abs(np.corrcoef(raw_test.get_data()[0], s_blink[split:])[0, 1])
        after = abs(np.corrcoef(cleaned.get_data()[0], s_blink[split:])[0, 1])

    check(
        "3c the blink is gone from the test half",
        after is not None and after < 0.25,
        "the blink correlation on the test half is still at or above 0.25. Check "
        "that ica.exclude holds the component with the largest train "
        "correlation, and that it is not empty." + suffix,
    )
    check(
        "3d the blink correlation on the test half dropped by at least 0.5",
        before is not None and after is not None and after < before - 0.5,
        "the correlation barely moved. A frozen ICA applied to unseen data "
        "should remove most of the blink, so the excluded component is "
        "probably the wrong one." + suffix,
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.4 complete. Move on to L3.5.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
