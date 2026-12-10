"""Exercises for Lecture L0.3: lists, tuples and dictionaries.

Run:

    python exercises.py

Replace every `None` with your answer. Do not edit anything below the
"self-check" line. The checker prints PASS or FAIL for each check and keeps
going, so you can see all ten results in one run.
"""

# ---------------------------------------------------------------- Exercise 1
# Indexing, negative indexing and length.
channels = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]

first_channel = None   # TODO: first item, using index 0
last_channel = None    # TODO: last item, using a negative index
num_channels = None    # TODO: total number of channels, using len()


# ---------------------------------------------------------------- Exercise 2
# Slicing a list and a string.
country = "Pakistan"

motor_channels = None  # TODO: slice ["C3", "Cz", "C4"] out of channels
country_prefix = None  # TODO: slice the first four characters of country


# ---------------------------------------------------------------- Exercise 3
# An independent copy. `updated_scores` must not be the same object as
# `original_scores`, and appending to it must leave the original unchanged.
original_scores = [80, 85, 90]

updated_scores = None  # TODO: copy the list, append 95 to the copy


# ---------------------------------------------------------------- Exercise 4
# The fixed shape of one recording: 288 trials, 6 channels, 985 time points.
# This must be a tuple, not a list.
data_shape = None      # TODO: (288, 6, 985)


# ---------------------------------------------------------------- Exercise 5
# Build the metadata dictionary, then look up a key that is not there.
eeg_metadata = None    # TODO: dict with subject_id, sampling_rate_hz,
                       #       channels, and data_shape

recording_notes = None  # TODO: eeg_metadata.get("notes", "none")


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
        "1a first_channel",
        first_channel == "Fz",
        f'expected "Fz" from channels[0], got {first_channel!r}',
    )
    check(
        "1b last_channel",
        last_channel == "Oz",
        f'expected "Oz" from channels[-1], got {last_channel!r}',
    )
    check(
        "1c num_channels",
        num_channels == 6,
        f"expected 6 from len(channels), got {num_channels!r}",
    )
    check(
        "2a motor_channels",
        motor_channels == ["C3", "Cz", "C4"],
        f'expected the slice channels[1:4], got {motor_channels!r}',
    )
    check(
        "2b country_prefix",
        country_prefix == "Paki",
        f'expected "Paki" from country[0:4], got {country_prefix!r}',
    )
    check(
        "3a updated_scores",
        updated_scores == [80, 85, 90, 95] and updated_scores is not original_scores,
        f"expected an independent copy [80, 85, 90, 95], got {updated_scores!r}",
    )
    check(
        "3b original_scores untouched",
        updated_scores is not None and original_scores == [80, 85, 90],
        f"original_scores changed to {original_scores!r}; use .copy()",
    )
    check(
        "4 data_shape is a tuple",
        isinstance(data_shape, tuple) and data_shape == (288, 6, 985),
        f"expected the tuple (288, 6, 985), got {data_shape!r} ({type(data_shape).__name__})",
    )

    metadata_ok = (
        isinstance(eeg_metadata, dict)
        and eeg_metadata.get("subject_id") == "S001"
        and eeg_metadata.get("sampling_rate_hz") == 250
        and eeg_metadata.get("channels") == channels
        and eeg_metadata.get("data_shape") == (288, 6, 985)
    )
    check(
        "5a eeg_metadata fields",
        metadata_ok,
        f"expected subject_id, sampling_rate_hz, channels and data_shape in the dict, got {eeg_metadata!r}",
    )
    check(
        "5b recording_notes",
        recording_notes == "none",
        f'expected "none" from .get with a fallback, got {recording_notes!r}',
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L0.3 complete. Move on to L0.4.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
