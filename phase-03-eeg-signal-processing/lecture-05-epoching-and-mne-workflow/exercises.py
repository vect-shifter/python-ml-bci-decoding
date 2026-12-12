"""Exercises for Lecture L3.5: epoching and the MNE workflow.

Run:

    python exercises.py

Complete each TODO. Do not edit anything below the "self-check" line. The
checker prints PASS or FAIL for each check and keeps going.
"""

import mne
import numpy as np


# ---------------------------------------------------------------- Exercise 1
def make_events_array(sample_indices, event_codes):
    """Build an MNE events array from two 1D integer arrays.

    MNE wants an integer array of shape ``(n_events, 3)``, one row per event:

        [sample_index, 0, event_code]

    The middle column is the previous trigger value and is zero for a plain
    recording. Return it as an integer array, not a float one.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 2
def create_clean_epochs(raw, events, event_id, reject_uv=150.0):
    """Cut ``raw`` into baseline-corrected, rejected epochs.

    Build and return an ``mne.Epochs`` object with:

    - ``tmin=-0.2``, ``tmax=0.8``
    - ``baseline=(-0.2, 0.0)``
    - ``reject=dict(eeg=reject_uv * 1e-6)``
    - ``preload=True``, ``verbose=False``

    The rejection threshold is in **volts**, which is why the argument arrives
    in microvolts and is multiplied by ``1e-6``. Passing 150 per volt removes
    every trial.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 3
def compute_p300_difference(epochs, ch_name="Pz", target_time=0.30):
    """Measure the target and standard amplitude at one time point.

    Steps:

    1. ``evoked_target = epochs["target"].average()`` and the same for
       ``"standard"``.
    2. Pick the time index closest to ``target_time`` with
       ``np.argmin(np.abs(evoked_target.times - target_time))``.
    3. Pick the channel index with ``epochs.ch_names.index(ch_name)``.
    4. Return ``(target_amp_uv, std_amp_uv)`` as floats in **microvolts**:
       ``evoked.data`` is in volts, so multiply by ``1e6``.
    """
    # TODO
    pass


# ---------------------------------------------------------------- Exercise 4
def extract_ml_arrays(epochs):
    """Return the (X, y) pair a classifier wants.

    ``X = epochs.get_data()``, shape ``(n_trials, n_channels, n_times)``.
    ``y = epochs.events[:, -1]``, shape ``(n_trials,)``, the integer codes from
    the third column of the events array.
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

    sfreq = 250.0
    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    event_id = {"target": 1, "standard": 2}
    rng = np.random.default_rng(42)

    samples = np.arange(500, 500 + 40 * 500, 500)
    codes = np.array([1 if index % 2 == 0 else 2 for index in range(40)])

    # ------------------------------------------------------------ exercise 1
    events = None
    events_error = None
    try:
        events = make_events_array(samples, codes)
    except Exception as exc:
        events_error = f"{type(exc).__name__}: {exc}"
    events_suffix = f" (error: {events_error})" if events_error else ""

    shape_ok = events is not None and np.shape(events) == (40, 3)
    check(
        "1a the events array has shape (40, 3)",
        shape_ok,
        "one row per event and three columns per row: "
        f"[sample, previous_value, code]. Got {np.shape(events)}" + events_suffix,
    )

    contents_ok = (
        shape_ok
        and np.asarray(events).dtype.kind in "iu"
        and np.array_equal(np.asarray(events)[:, 0], samples)
        and np.all(np.asarray(events)[:, 1] == 0)
        and np.array_equal(np.asarray(events)[:, 2], codes)
    )
    check(
        "1b the columns are sample index, zero, and event code",
        contents_ok,
        "the middle column must be all zeros and the third column must be the "
        "codes you were given, in the same order. Build the array with "
        "np.column_stack so the dtype stays integer." + events_suffix,
    )

    # ------------------------------------------------------------ exercise 2
    n_times = int(90.0 * sfreq)
    data = rng.normal(0.0, 10e-6, size=(len(ch_names), n_times))
    t_kernel = np.arange(-50, 200) / sfreq
    p300_wave = 18e-6 * np.exp(-0.5 * ((t_kernel - 0.30) / 0.05) ** 2)
    if shape_ok:
        for sample, _, code in events:
            if code == 1:
                data[2, sample - 50 : sample + 200] += p300_wave
        data[0, events[3, 0] + 50] += 260e-6
        data[1, events[12, 0] + 80] -= 260e-6

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data.copy(), info, verbose=False)

    epochs = None
    epochs_error = None
    if shape_ok:
        try:
            epochs = create_clean_epochs(raw, events, event_id, reject_uv=150.0)
        except Exception as exc:
            epochs_error = f"{type(exc).__name__}: {exc}"
    epochs_suffix = f" (error: {epochs_error})" if epochs_error else ""

    kept_ok = (
        isinstance(epochs, mne.Epochs)
        and len(epochs) == 38
    )
    check(
        "2a the epochs object keeps 38 of the 40 trials",
        kept_ok,
        "two trials carry a 260 uV spike and 150 uV peak-to-peak rejection "
        f"should drop exactly those, so 38 are left. Got "
        f"{len(epochs) if isinstance(epochs, mne.Epochs) else None}"
        + epochs_suffix,
    )

    baseline_ok = False
    if isinstance(epochs, mne.Epochs):
        baseline_mask = (epochs.times >= -0.2) & (epochs.times <= 0.0)
        baseline_means = epochs.get_data()[:, :, baseline_mask].mean(axis=-1)
        baseline_ok = bool(np.all(np.abs(baseline_means) < 1e-6))
    check(
        "2b the baseline window is spread to a mean of zero",
        baseline_ok,
        "every trial and channel should average near zero over -0.2 to 0.0 s, "
        "because baseline correction subtracts that mean. Pass "
        "baseline=(-0.2, 0.0)." + epochs_suffix,
    )

    times_ok = bool(
        isinstance(epochs, mne.Epochs)
        and abs(epochs.times[0] + 0.2) < 1e-9
        and abs(epochs.times[-1] - 0.8) < 1e-9
    )
    check(
        "2c each epoch runs from -0.2 s to 0.8 s",
        times_ok,
        "tmin is the start of the epoch relative to the stimulus and tmax is "
        "the end. Use tmin=-0.2 and tmax=0.8." + epochs_suffix,
    )

    # ------------------------------------------------------------ exercise 3
    measured = None
    p300_error = None
    if isinstance(epochs, mne.Epochs):
        try:
            measured = compute_p300_difference(epochs, ch_name="Pz", target_time=0.30)
        except Exception as exc:
            p300_error = f"{type(exc).__name__}: {exc}"
    p300_suffix = f" (error: {p300_error})" if p300_error else ""

    pair_ok = isinstance(measured, tuple) and len(measured) == 2
    target_uv = None
    std_uv = None
    if pair_ok:
        try:
            target_uv = float(measured[0])
            std_uv = float(measured[1])
        except (TypeError, ValueError):
            pair_ok = False

    check(
        "3a the measurement returns a (target_uv, std_uv) pair",
        pair_ok,
        "return two floats in microvolts, e.g. return target_uv, std_uv"
        + p300_suffix,
    )
    check(
        "3b the target ERP is positive on Pz at 300 ms",
        target_uv is not None and target_uv > 10.0,
        "the target amplitude should be most of the 18 uV that was injected. "
        "evoked.data is in volts, so multiply by 1e6 before comparing."
        + p300_suffix,
    )
    check(
        "3c the standard ERP is near zero and well below the target",
        std_uv is not None
        and target_uv is not None
        and abs(std_uv) < 6.0
        and target_uv > std_uv + 8.0,
        "the standard condition has no injected bump, so its average should sit "
        "near 0 uV. If both are large, you averaged the same condition twice."
        + p300_suffix,
    )

    # ------------------------------------------------------------ exercise 4
    extracted = None
    extract_error = None
    if isinstance(epochs, mne.Epochs):
        try:
            extracted = extract_ml_arrays(epochs)
        except Exception as exc:
            extract_error = f"{type(exc).__name__}: {exc}"
    extract_suffix = f" (error: {extract_error})" if extract_error else ""

    X = None
    y = None
    if isinstance(extracted, tuple) and len(extracted) == 2:
        X, y = extracted

    x_ok = bool(
        X is not None
        and np.ndim(X) == 3
        and np.shape(X) == (38, len(ch_names), 251)
    )
    check(
        "4a X is the 3D trial tensor (38, 4, 251)",
        x_ok,
        "epochs.get_data() returns (n_trials, n_channels, n_times). 40 events "
        "minus 2 rejected is 38, and -0.2 to 0.8 s at 250 Hz is 251 samples. "
        f"Got {np.shape(X)}" + extract_suffix,
    )

    y_ok = bool(
        X is not None
        and y is not None
        and np.shape(y) == (38,)
        and np.array_equal(np.asarray(y), np.asarray(epochs.events[:, -1]))
    )
    check(
        "4b y holds the integer class code for each kept trial",
        y_ok,
        "y = epochs.events[:, -1] gives one code per kept trial, in the same "
        f"order as X. Got {np.shape(y)}" + extract_suffix,
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L3.5 complete. Move on to L3.6.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
