"""Grade the Phase 3 project: EEG preprocessing pipeline.

Run from this folder:

    python check_project.py

The checker imports eeg_pipeline.py, builds a small synthetic six-channel
recording with numpy and mne (seeded, no downloads), and checks every stage of
the leak-free chain: the filters, train-only ICA, epoching and rejection, and
the Ledoit-Wolf covariances. It prints PASS or FAIL for each criterion in the
README and does not stop at the first failure.

The synthetic recording is split into a train half and a test half, with two
corrupted trials in the test half so rejection has something to remove. It
fits ICA a few times on 24 seconds of data, so expect about a minute on a
laptop. No figure is written and nothing is downloaded.
"""

import importlib
import os
import sys

import numpy as np
from scipy.signal import welch

try:
    import mne
except ImportError:  # pragma: no cover - only when the environment is bare
    print("The checker needs mne. Install it with: pip install mne")
    raise SystemExit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SFREQ = 250.0
N_SECONDS = 48.0
SPLIT_SECONDS = 24.0
CHANNELS = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
BLINK_WEIGHTS = np.array([1.0, 0.45, 0.25, 0.45, 0.15, 0.10])
EVENT_ID = {"left": 1, "right": 2}
REL_EVENT_TIMES = np.array([2.5, 5.5, 8.5, 11.5, 14.5, 17.5, 20.5])
CORRUPTED_TEST_TRIALS = (2, 5)
TMIN, TMAX = -0.2, 0.8
BASELINE = (-0.2, 0.0)
REJECT_UV = 150.0
N_SHORT_TIMES = 12
REQUIRED_KEYS = {
    "raw_train_filtered",
    "raw_test_filtered",
    "ica",
    "raw_test_clean",
    "epochs_test",
    "X_test",
    "y_test",
    "cov_test",
}
MNE_DATA_TYPES = {
    "Raw",
    "RawArray",
    "RawFIF",
    "RawEDF",
    "RawBrainVision",
    "Epochs",
    "EpochsArray",
    "EpochsFIF",
}


def load_module(name):
    """Import a project module, returning the module or an error string."""
    try:
        return importlib.import_module(name), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def make_recording(seed=42):
    """Build the synthetic train and test splits used by every criterion.

    The recording carries 1 Hz drift, 50 Hz mains hum, a mix of 10 and 20 Hz
    brain rhythms, sharp frontal blinks, and white noise. The test half also
    carries a 300 microvolt movement spike inside two of its trials, so
    peak-to-peak rejection has exactly two trials to remove.
    """
    rng = np.random.default_rng(seed)
    n_times = int(N_SECONDS * SFREQ)
    split = int(SPLIT_SECONDS * SFREQ)
    t = np.arange(n_times) / SFREQ

    mu = 10.0 * np.sin(2 * np.pi * 10.0 * t)
    beta = 6.0 * np.sin(2 * np.pi * 20.0 * t)
    drift = 60.0 * np.sin(2 * np.pi * 1.0 * t)
    mains = 30.0 * np.sin(2 * np.pi * 50.0 * t)

    blink = np.zeros(n_times)
    for center in np.arange(1.2, N_SECONDS, 2.5):
        blink += 100.0 * np.exp(-0.5 * ((t - center) / 0.030) ** 2)

    mu_weights = np.array([0.6, 1.0, 1.0, 1.0, 0.7, 0.3])
    beta_weights = np.array([0.3, 0.5, 0.4, 0.6, 0.8, 1.0])
    drift_weights = np.array([1.0, 0.8, 0.6, 0.8, 0.5, 0.3])

    data_uv = (
        np.outer(mu_weights, mu)
        + np.outer(beta_weights, beta)
        + np.outer(drift_weights, drift)
        + np.outer(np.ones(len(CHANNELS)), mains)
        + np.outer(BLINK_WEIGHTS, blink)
    )
    data_uv += rng.normal(0.0, 2.0, size=data_uv.shape)

    samples = (REL_EVENT_TIMES * SFREQ).astype(int)
    codes = np.tile([1, 2], len(REL_EVENT_TIMES))[: samples.size]
    events = np.column_stack(
        [samples, np.zeros(samples.size, dtype=int), codes]
    ).astype(int)

    # Two corrupted test trials: a short, common-mode movement spike.
    pulse = 300.0
    width = int(0.06 * SFREQ)
    for index in CORRUPTED_TEST_TRIALS:
        start = split + events[index, 0] + int(0.35 * SFREQ)
        data_uv[:, start : start + width] += pulse

    info = mne.create_info(CHANNELS, sfreq=SFREQ, ch_types="eeg")
    raw_train = mne.io.RawArray(
        data_uv[:, :split] * 1e-6, info, verbose=False
    )
    raw_test = mne.io.RawArray(
        data_uv[:, split:] * 1e-6, info, verbose=False
    )

    return {
        "raw_train": raw_train,
        "raw_test": raw_test,
        "events_train": events.copy(),
        "events_test": events.copy(),
        "blink_train": blink[:split],
        "blink_test": blink[split:],
    }


def mean_psd(data, sfreq=SFREQ):
    """Welch PSD averaged across channels for data shaped (channels, times)."""
    freqs, psd = welch(
        np.asarray(data, dtype=float), fs=sfreq, nperseg=1024, axis=-1
    )
    return freqs, psd.mean(axis=0)


def band_power(freqs, psd, low, high):
    """Mean power spectral density between low and high Hz, inclusive."""
    mask = (freqs >= low) & (freqs <= high)
    return float(psd[mask].mean())


def mean_abs_offdiagonal(mats):
    """Mean absolute off-diagonal entry of a stack of square matrices."""
    mats = np.asarray(mats, dtype=float)
    n_channels = mats.shape[-1]
    offdiag = ~np.eye(n_channels, dtype=bool)
    return float(np.abs(mats[..., offdiag]).mean())


def minimum_eigenvalue(mats):
    """Smallest eigenvalue over a stack of square matrices."""
    return float(np.linalg.eigvalsh(np.asarray(mats, dtype=float)).min())


def snapshot_files(root):
    """Set of file paths under root, ignoring Python's cache directory."""
    found = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name != "__pycache__"]
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), root)
            found.add(rel)
    return found


def run_checks():
    """Run every criterion and return 0 when all of them pass."""
    results = []

    def check(name, passed, hint):
        results.append(bool(passed))
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    # A file written at import time is a side effect the module must not have.
    files_before_import = snapshot_files(HERE)
    pipeline, pipeline_error = load_module("eeg_pipeline")
    if pipeline is None:
        print("Could not import eeg_pipeline.py")
        print(pipeline_error)
        print("Fix the error above, then run the checker again.")
        return 1
    files_after_import = snapshot_files(HERE)

    recording = make_recording()
    raw_train = recording["raw_train"]
    raw_test = recording["raw_test"]
    events_train = recording["events_train"]
    events_test = recording["events_test"]
    blink_train = recording["blink_train"]
    blink_test = recording["blink_test"]
    n_channels = len(CHANNELS)

    # ---------------------------------------------------------------- 1 API
    api = (
        "filter_raw",
        "fit_train_ica",
        "apply_ica",
        "epoch_and_reject",
        "compute_shrinkage_covariances",
        "build_pipeline",
    )
    missing = [
        name for name in api if not callable(getattr(pipeline, name, None))
    ]
    check(
        "1 the module exposes the six pipeline functions",
        not missing,
        f"missing or not callable: {missing}",
    )

    # ---------------------------------------------------- 2 filter makes a copy
    train_before_data = raw_train.get_data().copy()
    test_before_data = raw_test.get_data().copy()
    filtered_train = None
    filter_error = None
    try:
        filtered_train = pipeline.filter_raw(raw_train)
    except Exception as exc:
        filter_error = f"{type(exc).__name__}: {exc}"

    input_untouched = np.array_equal(raw_train.get_data(), train_before_data)
    returns_new = filtered_train is not None and filtered_train is not raw_train
    returns_raw = (
        filtered_train is not None
        and hasattr(filtered_train, "get_data")
        and np.asarray(filtered_train.get_data()).ndim == 2
    )
    copy_problems = []
    if filtered_train is None:
        copy_problems.append(f"call failed: {filter_error}")
    if not input_untouched:
        copy_problems.append("the input Raw was modified; start with raw.copy()")
    if not returns_new:
        copy_problems.append("the return value is the same object as the input")
    if not returns_raw:
        copy_problems.append("the return value is not an MNE Raw")
    check(
        "2 filter_raw returns a filtered copy and leaves the input untouched",
        input_untouched and returns_new and returns_raw,
        "; ".join(copy_problems) or "expected a filtered Raw copy",
    )

    # ------------------------------------------------------------ 3 band-pass
    bandpass_ok = False
    bandpass_hint = "filter_raw() failed, fix criterion 2 first"
    if filtered_train is not None and returns_raw:
        freqs_raw, psd_raw = mean_psd(train_before_data)
        freqs_filt, psd_filt = mean_psd(filtered_train.get_data())
        raw_high = band_power(freqs_raw, psd_raw, 52.0, 60.0)
        filt_high = band_power(freqs_filt, psd_filt, 52.0, 60.0)
        ratio = raw_high / filt_high if filt_high > 0 else np.inf
        bandpass_ok = ratio > 20.0
        bandpass_hint = (
            f"mean power in 52-60 Hz fell by only {ratio:.1f}x; a 4-40 Hz "
            "band-pass should cut it by more than 20x. Check the corners and "
            "the time axis."
        )
    check(
        "3 the 4-40 Hz band-pass removes power above 40 Hz",
        bandpass_ok,
        bandpass_hint,
    )

    # ---------------------------------------------------------------- 4 notch
    notch_ok = False
    notch_hint = "filter_raw() failed, fix criterion 2 first"
    if filtered_train is not None and returns_raw:
        try:
            bandpass_only = pipeline.filter_raw(
                raw_train, l_freq=4.0, h_freq=40.0, notch_freq=None
            )
            freqs_bp, psd_bp = mean_psd(bandpass_only.get_data())
            freqs_notch, psd_notch = mean_psd(filtered_train.get_data())
            p50_bandpass = band_power(freqs_bp, psd_bp, 49.0, 51.0)
            p50_notch = band_power(freqs_notch, psd_notch, 49.0, 51.0)
            ratio = p50_bandpass / p50_notch if p50_notch > 0 else np.inf
            notch_ok = ratio > 10.0
            notch_hint = (
                f"50 Hz power is only {ratio:.1f}x lower with the notch; "
                "expected more than 10x. Skip the notch when notch_freq is "
                "None, and apply it when notch_freq is 50.0."
            )
        except Exception as exc:
            notch_hint = (
                "filter_raw(..., notch_freq=None) failed: "
                f"{type(exc).__name__}: {exc}"
            )
    check(
        "4 the 50 Hz notch removes mains hum when it is asked for",
        notch_ok,
        notch_hint,
    )

    # ------------------------------------------------- 5 ICA fitted on train only
    ica = None
    ica_error = None
    filtered_train_data = None
    if filtered_train is not None and returns_raw:
        filtered_train_data = np.asarray(
            filtered_train.get_data(), dtype=float
        ).copy()
        try:
            ica = pipeline.fit_train_ica(
                filtered_train, n_components=5, exclude_indices=[]
            )
        except Exception as exc:
            ica_error = f"{type(exc).__name__}: {exc}"

    train_frozen = (
        filtered_train_data is not None
        and np.array_equal(filtered_train.get_data(), filtered_train_data)
    )
    test_untouched = np.array_equal(raw_test.get_data(), test_before_data)
    n_train_times = (
        None if filtered_train_data is None else filtered_train_data.shape[-1]
    )
    n_samples = getattr(ica, "n_samples_", None) if ica is not None else None
    exclude = (
        list(getattr(ica, "exclude", []) or []) if ica is not None else None
    )
    fits_train = (
        n_samples is not None
        and n_train_times is not None
        and n_samples <= n_train_times
    )
    ica_problems = []
    if ica is None:
        ica_problems.append(f"call failed: {ica_error}")
    else:
        if not train_frozen:
            ica_problems.append("fitting modified the filtered training Raw")
        if not test_untouched:
            ica_problems.append("the test Raw changed before any transform")
        if n_samples is None:
            ica_problems.append(
                "return the fitted mne.preprocessing.ICA; n_samples_ is "
                "missing, so the grader cannot see what was fitted"
            )
        elif not fits_train:
            ica_problems.append(
                f"ica.n_samples_={n_samples} exceeds the {n_train_times} "
                "training samples; fit ICA on raw_train only"
            )
        if exclude != []:
            ica_problems.append(
                f"ica.exclude={exclude} although exclude_indices was []"
            )
    check(
        "5 ICA is fitted on the training split only",
        ica is not None
        and train_frozen
        and test_untouched
        and fits_train
        and exclude == [],
        "; ".join(ica_problems) or "expected an ICA fitted on raw_train only",
    )

    # ----------------------------------------- 6 frozen ICA applied to the test
    filtered_test = None
    if filtered_train is not None and returns_raw:
        try:
            filtered_test = pipeline.filter_raw(raw_test)
        except Exception:
            filtered_test = None

    bad_ic = None
    frozen_ok = False
    frozen_hint = "the frozen ICA check did not run"
    if ica is not None and filtered_test is not None:
        try:
            sources = ica.get_sources(filtered_train).get_data()
            correlations = [
                abs(float(np.corrcoef(source, blink_train)[0, 1]))
                for source in sources
            ]
            bad_ic = int(np.argmax(correlations))
        except Exception as exc:
            frozen_hint = (
                "could not read the ICA sources from the fitted object: "
                f"{type(exc).__name__}: {exc}. Return the mne.preprocessing.ICA."
            )

    if bad_ic is not None and filtered_test is not None:
        try:
            ica_frozen = pipeline.fit_train_ica(
                filtered_train, n_components=5, exclude_indices=[bad_ic]
            )
            test_filtered_data = filtered_test.get_data().copy()
            test_clean = pipeline.apply_ica(ica_frozen, filtered_test)
            test_clean_again = pipeline.apply_ica(ica_frozen, filtered_test)
            exclude_set = list(getattr(ica_frozen, "exclude", []) or [])
            corr_before = abs(
                float(np.corrcoef(test_filtered_data[0], blink_test)[0, 1])
            )
            corr_after = abs(
                float(
                    np.corrcoef(test_clean.get_data()[0], blink_test)[0, 1]
                )
            )
            apply_untouched = np.array_equal(
                filtered_test.get_data(), test_filtered_data
            )
            repeatable = np.allclose(
                test_clean.get_data(), test_clean_again.get_data()
            )
            frozen_ok = (
                exclude_set == [bad_ic]
                and apply_untouched
                and repeatable
                and corr_before > 0.2
                and corr_after <= 0.5 * corr_before
            )
            if not frozen_ok:
                frozen_hint = (
                    f"blink correlation on the test split went "
                    f"{corr_before:.2f} -> {corr_after:.2f} with IC{bad_ic} "
                    "excluded; expected it at least to halve. Set ica.exclude "
                    "in fit_train_ica and let apply_ica use that frozen ICA."
                )
        except Exception as exc:
            frozen_hint = f"{type(exc).__name__}: {exc}"
    check(
        "6 the frozen ICA is applied to the held-out test split",
        frozen_ok,
        frozen_hint,
    )

    # ---------------------------------------------------- 7 epoching and shapes
    epochs = None
    X = None
    y = None
    epochs_error = None
    epochs_input_before = None
    if filtered_test is not None:
        epochs_input_before = filtered_test.get_data().copy()
        try:
            epochs, X, y = pipeline.epoch_and_reject(
                filtered_test,
                events_test,
                EVENT_ID,
                TMIN,
                TMAX,
                BASELINE,
                REJECT_UV,
            )
        except Exception as exc:
            epochs_error = f"{type(exc).__name__}: {exc}"

    shape_ok = False
    shape_problems = []
    looks_epochs = (
        epochs is not None
        and hasattr(epochs, "get_data")
        and hasattr(epochs, "times")
        and hasattr(epochs, "events")
    )
    if epochs is None:
        shape_problems.append(f"call failed: {epochs_error}")
    elif not looks_epochs:
        shape_problems.append("the first return value is not an mne.Epochs")
    else:
        try:
            X_array = np.asarray(X, dtype=float)
            y_array = np.asarray(y)
            n_kept = len(epochs)
            if X_array.ndim != 3:
                shape_problems.append(
                    f"X must be 3D (trials, channels, times), got {X_array.shape}"
                )
            elif X_array.shape != (n_kept, n_channels, len(epochs.times)):
                shape_problems.append(
                    f"X {X_array.shape} disagrees with epochs "
                    f"({n_kept}, {n_channels}, {len(epochs.times)})"
                )
            if y_array.ndim != 1 or len(y_array) != n_kept:
                shape_problems.append(
                    f"y must be 1D with {n_kept} labels, got {y_array.shape}"
                )
            if abs(float(epochs.times[0]) - TMIN) > 1.0 / SFREQ:
                shape_problems.append(
                    f"epochs start at {epochs.times[0]:.3f} s, expected "
                    f"{TMIN} s"
                )
            if abs(float(epochs.times[-1]) - TMAX) > 1.0 / SFREQ:
                shape_problems.append(
                    f"epochs end at {epochs.times[-1]:.3f} s, expected "
                    f"{TMAX} s"
                )
            if epochs_input_before is not None and not np.array_equal(
                filtered_test.get_data(), epochs_input_before
            ):
                shape_problems.append(
                    "epoch_and_reject modified the Raw it was given"
                )
        except Exception as exc:
            shape_problems.append(f"{type(exc).__name__}: {exc}")
        shape_ok = not shape_problems
    check(
        "7 epoch_and_reject returns the right shapes and time window",
        shape_ok,
        "; ".join(shape_problems) or "expected (n_trials, C, T) epochs",
    )

    # ------------------------------------------------------- 8 baseline applied
    baseline_ok = False
    baseline_hint = "epoching failed, fix criterion 7 first"
    if shape_ok:
        try:
            times = np.asarray(epochs.times, dtype=float)
            window = (times >= BASELINE[0] - 1e-9) & (
                times <= BASELINE[1] + 1e-9
            )
            means = np.asarray(X, dtype=float)[:, :, window].mean(axis=2)
            empirical = means.size > 0 and float(np.abs(means).max()) < 1e-9
            declared_value = getattr(epochs, "baseline", None)
            declared = declared_value is not None and np.allclose(
                np.asarray(declared_value, dtype=float),
                np.asarray(BASELINE, dtype=float),
            )
            baseline_ok = empirical and declared
            if not empirical:
                baseline_hint = (
                    "baseline window mean is "
                    f"{float(np.abs(means).max()):.3e} V, not zero; pass "
                    "baseline=(-0.2, 0.0) to mne.Epochs"
                )
            elif not declared:
                baseline_hint = (
                    f"epochs.baseline is {declared_value!r}, expected "
                    f"{BASELINE!r}"
                )
        except Exception as exc:
            baseline_hint = f"{type(exc).__name__}: {exc}"
    check(
        "8 baseline correction is applied over the requested window",
        baseline_ok,
        baseline_hint,
    )

    # ---------------------------------------------- 9 rejection removes artifacts
    rejection_ok = False
    rejection_hint = "epoching failed, fix criterion 7 first"
    if shape_ok:
        selection = getattr(epochs, "selection", None)
        kept = (
            set(int(index) for index in np.asarray(selection).tolist())
            if selection is not None
            else None
        )
        dropped_count = len(events_test) - len(epochs)
        corrupted_kept = (
            sorted(set(CORRUPTED_TEST_TRIALS) & kept)
            if kept is not None
            else []
        )
        rejection_ok = (
            kept is not None
            and dropped_count == len(CORRUPTED_TEST_TRIALS)
            and not corrupted_kept
        )
        if kept is None:
            rejection_hint = (
                "return a real mne.Epochs; the grader reads epochs.selection "
                "to see which events survived"
            )
        elif dropped_count != len(CORRUPTED_TEST_TRIALS):
            rejection_hint = (
                f"{dropped_count} trials were dropped, expected "
                f"{len(CORRUPTED_TEST_TRIALS)}; pass "
                "reject={'eeg': reject_uv * 1e-6} with reject_uv in microvolts"
            )
        elif corrupted_kept:
            rejection_hint = (
                f"corrupted trial indices {corrupted_kept} survived; raise "
                "the rejection to remove the 300 uV spikes"
            )
    check(
        "9 peak-to-peak rejection removes the corrupted trials",
        rejection_ok,
        rejection_hint,
    )

    # ------------------------------------------------------------ 10 labels
    labels_ok = False
    labels_hint = "epoching failed, fix criterion 7 first"
    if shape_ok:
        try:
            codes = np.asarray(epochs.events)[:, 2]
            y_array = np.asarray(y)
            if y_array.ndim == 1 and len(y_array) == len(codes):
                pairs = set(zip(codes.tolist(), y_array.tolist()))
                labels_ok = (
                    len(pairs) == len(np.unique(codes))
                    and len(np.unique(y_array)) == len(np.unique(codes))
                )
                if not labels_ok:
                    labels_hint = (
                        "y does not line up with the kept epochs; take it "
                        "from epochs.events[:, 2] so row i carries the label "
                        "of the event that produced it"
                    )
            else:
                labels_hint = (
                    f"y shape {y_array.shape} does not match {len(codes)} "
                    "kept epochs"
                )
        except Exception as exc:
            labels_hint = f"{type(exc).__name__}: {exc}"
    check(
        "10 labels are aligned with the kept epochs",
        labels_ok,
        labels_hint,
    )

    # -------------------------------------------------------- 11 covariances
    covariances = None
    cov_error = None
    if shape_ok:
        try:
            covariances = np.asarray(
                pipeline.compute_shrinkage_covariances(X), dtype=float
            )
        except Exception as exc:
            cov_error = f"{type(exc).__name__}: {exc}"

    symmetry_ok = False
    symmetry_hint = "compute_shrinkage_covariances() failed, fix criterion 7 first"
    if covariances is not None:
        expected = (len(X), n_channels, n_channels)
        if covariances.ndim != 3 or covariances.shape != expected:
            symmetry_hint = (
                f"expected shape {expected}, got {covariances.shape}"
            )
        else:
            scale = float(np.abs(covariances).max())
            scale = scale if scale > 0 else 1.0
            asymmetry = float(
                np.abs(
                    covariances - covariances.transpose(0, 2, 1)
                ).max()
                / scale
            )
            symmetry_ok = asymmetry < 1e-6
            symmetry_hint = (
                f"largest asymmetry is {asymmetry:.2e} of the matrix scale; "
                "a covariance must be symmetric. Use (S + S.T) / 2 if you "
                "build S by hand."
            )
    elif cov_error is not None:
        symmetry_hint = f"call failed: {cov_error}"
    check(
        "11 every covariance matrix is symmetric",
        symmetry_ok,
        symmetry_hint,
    )

    # ----------------------------------------------------------- 12 strictly SPD
    spd_ok = False
    spd_hint = "fix criterion 11 first"
    if symmetry_ok:
        min_eig = minimum_eigenvalue(covariances)
        spd_ok = min_eig > 0.0
        spd_hint = (
            f"smallest eigenvalue is {min_eig:.3e}; every covariance must be "
            "strictly positive definite. Ledoit-Wolf guarantees it, so assert "
            "min_eig > 0 in compute_shrinkage_covariances."
        )
    check(
        "12 every covariance matrix is strictly positive definite",
        spd_ok,
        spd_hint,
    )

    # ---------------------------------------------------------- 13 shrinkage
    shrinkage_ok = False
    shrinkage_hint = "fix criterion 12 first"
    if spd_ok:
        try:
            short = np.asarray(X, dtype=float)[:, :, :N_SHORT_TIMES]
            cov_short = np.asarray(
                pipeline.compute_shrinkage_covariances(short), dtype=float
            )
            sample = np.stack(
                [np.cov(trial, bias=True) for trial in short]
            )
            raw_off = mean_abs_offdiagonal(sample)
            shrunk_off = mean_abs_offdiagonal(cov_short)
            raw_trace = float(
                np.trace(sample, axis1=1, axis2=2).mean()
            )
            shrunk_trace = float(
                np.trace(cov_short, axis1=1, axis2=2).mean()
            )
            trace_close = (
                raw_trace > 0
                and abs(shrunk_trace - raw_trace) <= 0.05 * raw_trace
            )
            offdiag_shrunk = (
                raw_off > 0
                and shrunk_off > 0
                and shrunk_off <= 0.90 * raw_off
            )
            shrinkage_ok = trace_close and offdiag_shrunk
            if not offdiag_shrunk:
                ratio = shrunk_off / raw_off if raw_off > 0 else np.nan
                shrinkage_hint = (
                    "mean off-diagonal magnitude is "
                    f"{ratio:.2f} of the sample covariance on a short "
                    "window; Ledoit-Wolf should pull it clearly towards "
                    "zero: C = (1 - alpha) * S + alpha * mu * I"
                )
            elif not trace_close:
                shrinkage_hint = (
                    f"trace {shrunk_trace:.3e} differs from the sample trace "
                    f"{raw_trace:.3e}; do not normalise the estimate"
                )
        except Exception as exc:
            shrinkage_hint = f"{type(exc).__name__}: {exc}"
    check(
        "13 Ledoit-Wolf shrinkage pulls off-diagonals towards zero",
        shrinkage_ok,
        shrinkage_hint,
    )

    # ------------------------------------- 14 the split is filtered separately
    build_error = None
    result_a = None
    result_b = None
    bad_list = [bad_ic] if bad_ic is not None else None
    try:
        result_a = pipeline.build_pipeline(
            raw_train=raw_train,
            raw_test=raw_test,
            events_train=events_train,
            events_test=events_test,
            event_id=EVENT_ID,
            tmin=TMIN,
            tmax=TMAX,
            baseline=BASELINE,
            reject_uv=REJECT_UV,
            n_components=5,
            exclude_indices=bad_list,
        )
        result_b = pipeline.build_pipeline(
            raw_train=raw_train,
            raw_test=raw_test,
            events_train=events_train,
            events_test=events_test,
            event_id=EVENT_ID,
            tmin=TMIN,
            tmax=TMAX,
            baseline=BASELINE,
            reject_uv=REJECT_UV,
            n_components=5,
            exclude_indices=bad_list,
        )
    except Exception as exc:
        build_error = f"{type(exc).__name__}: {exc}"

    per_split_ok = False
    per_split_hint = "build_pipeline() failed, fix criterion 15 first"
    if result_a is not None and filtered_train is not None:
        try:
            same_train = np.allclose(
                result_a["raw_train_filtered"].get_data(),
                filtered_train.get_data(),
                rtol=1e-6,
                atol=1e-20,
            )
            same_test = np.allclose(
                result_a["raw_test_filtered"].get_data(),
                filtered_test.get_data(),
                rtol=1e-6,
                atol=1e-20,
            )
            per_split_ok = same_train and same_test
            per_split_hint = (
                "raw_train_filtered or raw_test_filtered differs from "
                "filter_raw() on the same split; build_pipeline must filter "
                "each split on its own, never a concatenated recording"
            )
        except Exception as exc:
            per_split_hint = f"{type(exc).__name__}: {exc}"
    elif build_error is not None:
        per_split_hint = f"build_pipeline() failed: {build_error}"
    check(
        "14 train and test are filtered separately, with no boundary leakage",
        per_split_ok,
        per_split_hint,
    )

    # ------------------------------------------- 15 importable and reusable
    pipeline_problems = []
    if result_a is None:
        pipeline_problems.append(f"build_pipeline failed: {build_error}")
    elif not isinstance(result_a, dict):
        pipeline_problems.append(
            "build_pipeline must return a dict, got "
            f"{type(result_a).__name__}"
        )
    else:
        missing_keys = sorted(REQUIRED_KEYS - set(result_a.keys()))
        if missing_keys:
            pipeline_problems.append(f"missing result keys {missing_keys}")
        if result_b is None:
            pipeline_problems.append(f"the second call failed: {build_error}")
        else:
            try:
                result_epochs = result_a["epochs_test"]
                X_a = np.asarray(result_a["X_test"], dtype=float)
                y_a = np.asarray(result_a["y_test"])
                cov_a = np.asarray(result_a["cov_test"], dtype=float)
                X_b = np.asarray(result_b["X_test"], dtype=float)
                cov_b = np.asarray(result_b["cov_test"], dtype=float)
                n_kept = len(result_epochs)
                if X_a.shape != (n_kept, n_channels, len(result_epochs.times)):
                    pipeline_problems.append(
                        f"X_test {X_a.shape} disagrees with epochs_test"
                    )
                if cov_a.shape != (n_kept, n_channels, n_channels):
                    pipeline_problems.append(
                        f"cov_test {cov_a.shape} disagrees with epochs_test"
                    )
                elif not minimum_eigenvalue(cov_a) > 0:
                    pipeline_problems.append(
                        "cov_test is not strictly positive definite"
                    )
                codes = np.asarray(result_epochs.events)[:, 2]
                pairs = set(zip(codes.tolist(), y_a.tolist()))
                aligned = (
                    y_a.ndim == 1
                    and len(y_a) == len(codes)
                    and len(pairs) == len(np.unique(codes))
                    and len(np.unique(y_a)) == len(np.unique(codes))
                )
                if not aligned:
                    pipeline_problems.append(
                        "y_test is not aligned with epochs_test"
                    )
                if not (
                    np.allclose(X_a, X_b) and np.allclose(cov_a, cov_b)
                ):
                    pipeline_problems.append(
                        "two calls on the same input disagree; seed the ICA "
                        "with RANDOM_STATE and keep no state between calls"
                    )
            except Exception as exc:
                pipeline_problems.append(
                    f"reading the result failed: {type(exc).__name__}: {exc}"
                )

    hidden = [
        name
        for name, value in vars(pipeline).items()
        if type(value).__name__ in MNE_DATA_TYPES
    ]
    if hidden:
        pipeline_problems.append(
            f"module-level recording objects found: {hidden}; build data "
            "inside functions"
        )
    if files_after_import != files_before_import:
        created = sorted(files_after_import - files_before_import)
        pipeline_problems.append(f"importing the module wrote files: {created}")
    check(
        "15 the module is importable and reusable, with no hidden state",
        not pipeline_problems,
        "; ".join(pipeline_problems) or "expected a clean, reusable module",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} criteria passed")
    if passed == total:
        print("Phase 3 project complete.")
    else:
        print("Fix the failures above and run the checker again.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
