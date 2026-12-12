"""Phase 3 project: EEG preprocessing pipeline.

Run from this folder, once the TODOs are filled in:

    python check_project.py

The grader imports this module, calls the six functions below on a small
synthetic recording, and checks the result, so keep the names and the
signatures exactly as they are.

Order matters, and this is the order the project is graded in:

    raw_train, raw_test        split first, before a filter touches a sample
      -> filter_raw()          band-pass and notch, each split on its own
      -> fit_train_ica()       fitted on the training split only
      -> apply_ica()           the frozen unmixing matrix, to either split
      -> epoch_and_reject()    baseline correction, then peak-to-peak rejection
      -> compute_shrinkage_covariances()  Ledoit-Wolf, asserted strictly SPD

Units: MNE stores EEG in volts, so a 20 microvolt rhythm is 20e-6. Keep that
unit throughout. X is in volts and a covariance matrix is in volts squared.
"""

import mne
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

# Fixed, so two runs of the same script agree.
RANDOM_STATE = 42

# The standard motor imagery recipe from L3.3.
L_FREQ = 4.0
H_FREQ = 40.0
NOTCH_FREQ = 50.0


def filter_raw(raw, l_freq=L_FREQ, h_freq=H_FREQ, notch_freq=NOTCH_FREQ):
    """Band-pass and notch one recording, returning a new Raw.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        The recording to filter. It must be left untouched.
    l_freq, h_freq : float
        Band-pass corners in Hz. The default 4 to 40 Hz keeps theta through
        beta and drops drift below the band and most muscle above it.
    notch_freq : float or None
        Mains frequency in Hz. ``None`` skips the notch. The grader uses that
        to test the notch on its own, so do not ignore the argument.

    Returns
    -------
    mne.io.BaseRaw
        A filtered copy. MNE filters in place, so the first line inside the
        body has to copy the object you were given, and the input Raw must
        still hold its original samples when the function returns.
    """
    # TODO: copy the Raw, band-pass it, notch it, return the copy.
    #
    #   filtered = raw.copy()
    #   filtered.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    #   if notch_freq is not None:
    #       filtered.notch_filter(freqs=notch_freq, verbose=False)
    #   return filtered
    #
    # A scipy alternative is fine too: butter(..., output="sos") with
    # sosfiltfilt, then iirnotch with filtfilt, applied to the data and loaded
    # back with mne.io.RawArray. Whatever you choose, the input stays as it
    # was and the return value is a new Raw.
    raise NotImplementedError(
        "filter_raw(): TODO - copy the Raw, apply the 4-40 Hz band-pass and "
        "the 50 Hz notch, and return the copy without touching the input."
    )


def fit_train_ica(raw_train, n_components=None, exclude_indices=None):
    """Fit ICA on the training split only, with the exclusions frozen in.

    The split happens before this call, so ``raw_train`` is the only recording
    this function may read. Fit the unmixing matrix here; every later apply is
    a fixed matrix multiply (see :func:`apply_ica`).

    Parameters
    ----------
    raw_train : mne.io.BaseRaw
        The already filtered training split. Do not modify it.
    n_components : int or None
        Number of independent components. ``None`` lets MNE use the rank of
        the data.
    exclude_indices : list of int or None
        Component indices that carry artifacts, for example the blink
        component. ``None`` means keep every component.

    Returns
    -------
    mne.preprocessing.ICA
        The fitted object, with ``ica.exclude`` set to ``exclude_indices``
        (an empty list when the argument is None). The grader reads
        ``n_samples_`` and ``exclude`` from it, so return the MNE ICA itself
        and not a wrapper.
    """
    # TODO: build and fit the ICA on raw_train only.
    #
    #   ica = mne.preprocessing.ICA(
    #       n_components=n_components,
    #       random_state=RANDOM_STATE,
    #       max_iter="auto",
    #       verbose=False,
    #   )
    #   ica.fit(raw_train, verbose=False)
    #   ica.exclude = list(exclude_indices or [])
    #   return ica
    #
    # The blink component is the one whose source signal correlates most with
    # the frontal channels; the notebook picks it from the training split and
    # passes its index in exclude_indices.
    raise NotImplementedError(
        "fit_train_ica(): TODO - fit mne.preprocessing.ICA on raw_train only "
        "and set ica.exclude = list(exclude_indices or [])."
    )


def apply_ica(ica, raw):
    """Apply a frozen ICA to a recording, returning a cleaned copy.

    No fitting happens here: the unmixing matrix already exists and the same
    matrix is reused for every recording, including the held-out test split.
    That is what makes the transform leak-free.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        A fitted ICA, normally the one returned by :func:`fit_train_ica`.
    raw : mne.io.BaseRaw
        The recording to clean. Do not modify it.

    Returns
    -------
    mne.io.BaseRaw
        A cleaned copy with the components in ``ica.exclude`` removed.
    """
    # TODO: apply the frozen ICA to a copy and return the copy.
    #
    #   cleaned = raw.copy()
    #   ica.apply(cleaned, verbose=False)
    #   return cleaned
    #
    # ica.apply() is in place, like MNE's filters, so the copy is not optional.
    # Applying the same ica to the same raw twice must give the same numbers.
    raise NotImplementedError(
        "apply_ica(): TODO - copy the Raw, call ica.apply() on the copy, and "
        "return it. Fitting anything here would leak test data."
    )


def epoch_and_reject(raw, events, event_id, tmin, tmax, baseline, reject_uv):
    """Cut events into baseline-corrected epochs and reject the large ones.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        The filtered recording to epoch. Do not modify it.
    events : ndarray, shape (n_events, 3)
        MNE event array from ``mne.find_events`` or built by hand.
    event_id : dict
        Mapping from label name to event code, for example
        ``{"left": 1, "right": 2}``.
    tmin, tmax : float
        Epoch window in seconds, relative to the event.
    baseline : tuple of (float, float)
        Baseline window in seconds, for example ``(-0.2, 0.0)``.
    reject_uv : float
        Peak-to-peak rejection threshold in microvolts, for example ``150``.
        MNE's ``reject`` dictionary wants volts, so convert once here.

    Returns
    -------
    epochs : mne.Epochs
        The clean epochs, with the rejected trials already dropped.
    X : ndarray, shape (n_trials, n_channels, n_times)
        The epoch data in volts.
    y : ndarray, shape (n_trials,)
        One integer label per kept trial, aligned row for row with X. The
        event codes from ``epochs.events[:, 2]`` are the simplest choice.
    """
    # TODO: build the Epochs, then read X and y out of them.
    #
    #   epochs = mne.Epochs(
    #       raw,
    #       events,
    #       event_id=event_id,
    #       tmin=tmin,
    #       tmax=tmax,
    #       baseline=baseline,
    #       reject={"eeg": reject_uv * 1e-6},
    #       preload=True,
    #       verbose=False,
    #   )
    #   X = epochs.get_data(copy=True)
    #   y = epochs.events[:, 2]
    #   return epochs, X, y
    #
    # Baseline correction and rejection happen inside Epochs, so do not
    # subtract a baseline by hand afterwards: that would subtract it twice.
    raise NotImplementedError(
        "epoch_and_reject(): TODO - build mne.Epochs with baseline and "
        "reject={'eeg': reject_uv * 1e-6}, then return (epochs, X, y) with "
        "y taken from the kept events."
    )


def compute_shrinkage_covariances(X):
    """Return one Ledoit-Wolf covariance matrix per trial, verified strictly SPD.

    A sample covariance from a short trial is noisy and can be close to
    singular. Ledoit-Wolf pulls it towards a scaled identity and chooses the
    amount from the data, which keeps every matrix invertible, a requirement
    for every Riemannian method in Phase 4.

    Parameters
    ----------
    X : ndarray, shape (n_trials, n_channels, n_times)
        Epoch data in volts.

    Returns
    -------
    ndarray, shape (n_trials, n_channels, n_channels)
        One symmetric, strictly positive-definite covariance per trial, in the
        same units as X (volts squared). Do not normalise or rescale: the
        trace of the estimate should stay close to the trace of the sample
        covariance.

    Notes
    -----
    If ``pyriemann`` is installed,
    ``pyriemann.estimation.Covariances(estimator="lwf")`` does this in one
    line. Otherwise write the estimate yourself:

        S = np.cov(trial, bias=True)          # or trial @ trial.T / n_times
        mu = np.trace(S) / n_channels
        C = (1 - alpha) * S + alpha * mu * np.eye(n_channels)

    where ``alpha`` is the Ledoit-Wolf shrinkage intensity in (0, 1).
    ``sklearn.covariance.LedoitWolf`` computes the same estimate. Whichever
    route you take, assert that every matrix is strictly SPD before returning:
    ``min_eig = np.linalg.eigvalsh(C).min()`` and ``assert min_eig > 0``.
    """
    # TODO: one covariance per trial, Ledoit-Wolf shrinkage, SPD assertion.
    #
    # A hand-rolled loop looks like:
    #
    #   covariances = np.empty((
    #       X.shape[0], X.shape[1], X.shape[1]))
    #   for index, trial in enumerate(X):
    #       raw_cov = np.cov(trial, bias=True)
    #       mu = np.trace(raw_cov) / trial.shape[0]
    #       alpha = ...                 # the Ledoit-Wolf formula
    #       covariances[index] = (
    #           (1.0 - alpha) * raw_cov + alpha * mu * np.eye(raw_cov.shape[0])
    #       )
    #   eigenvalues = np.linalg.eigvalsh(covariances)
    #   assert eigenvalues.min() > 0.0, "a covariance is not strictly SPD"
    #   return covariances
    raise NotImplementedError(
        "compute_shrinkage_covariances(): TODO - return one Ledoit-Wolf "
        "covariance per trial and assert every matrix is strictly SPD."
    )


def build_pipeline(
    raw_train,
    raw_test,
    events_train,
    events_test,
    event_id,
    *,
    tmin=-0.2,
    tmax=0.8,
    baseline=(-0.2, 0.0),
    reject_uv=150.0,
    l_freq=L_FREQ,
    h_freq=H_FREQ,
    notch_freq=NOTCH_FREQ,
    n_components=None,
    exclude_indices=None,
):
    """Run the whole leak-free chain and return every intermediate result.

    Call the five stage functions in order. The two recordings are filtered
    separately, ICA is fitted on ``raw_train_filtered`` only, and the frozen
    ICA is applied to both splits. Then epoch the test split, reject on
    peak-to-peak, and compute the covariances.

    Parameters
    ----------
    raw_train, raw_test : mne.io.BaseRaw
        The two splits, already separated. Never concatenate them.
    events_train, events_test : ndarray
        Event arrays for each split.
    event_id : dict
        Label name to event code, for example ``{"left": 1, "right": 2}``.
    tmin, tmax, baseline, reject_uv
        Passed through to :func:`epoch_and_reject`, in seconds and microvolts.
    l_freq, h_freq, notch_freq
        Passed through to :func:`filter_raw`.
    n_components, exclude_indices
        Passed through to :func:`fit_train_ica`.

    Returns
    -------
    dict
        At least these keys, with the test split computed from the training
        split's frozen state:

        ``raw_train_filtered``, ``raw_test_filtered``  filtered copies
        ``ica``                                        fitted on train only
        ``raw_test_clean``                             test after frozen ICA
        ``epochs_test``, ``X_test``, ``y_test``        clean test epochs
        ``cov_test``                                   test covariances

        The matching train keys are recommended, not required:
        ``raw_train_clean``, ``epochs_train``, ``X_train``, ``y_train``,
        ``cov_train``.

    Notes
    -----
    Keep no state between calls. Two runs on the same input must produce the
    same numbers, so pass ``RANDOM_STATE`` to the ICA and do not cache
    anything in a module-level variable.
    """
    # TODO: chain the stages. Sketch:
    #
    #   raw_train_filtered = filter_raw(raw_train, l_freq, h_freq, notch_freq)
    #   raw_test_filtered = filter_raw(raw_test, l_freq, h_freq, notch_freq)
    #   ica = fit_train_ica(
    #       raw_train_filtered, n_components, exclude_indices)
    #   raw_train_clean = apply_ica(ica, raw_train_filtered)
    #   raw_test_clean = apply_ica(ica, raw_test_filtered)
    #   epochs_test, X_test, y_test = epoch_and_reject(
    #       raw_test_clean, events_test, event_id,
    #       tmin, tmax, baseline, reject_uv)
    #   cov_test = compute_shrinkage_covariances(X_test)
    #   return {...}
    #
    # Epoch the test split after the ICA, not before: the order is fixed by
    # the pipeline diagram, and it is the order the grader assumes.
    raise NotImplementedError(
        "build_pipeline(): TODO - run filter, train-only ICA, frozen apply, "
        "epoch_and_reject and shrinkage covariances, and return the dict of "
        "results described in the docstring."
    )
