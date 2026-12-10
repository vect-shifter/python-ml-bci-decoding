"""Small reusable helpers for Phase 0.

Run the demo in this file:

    python utils.py

Or import the functions from another file in the same folder:

    from utils import compute_mean, filter_valid
"""


def compute_mean(values):
    """Return the arithmetic mean of a non-empty sequence of numbers."""
    if not values:
        raise ValueError("compute_mean needs at least one value")
    return sum(values) / len(values)


def filter_valid(values, low=0, high=100):
    """Return a new list with only the values inside [low, high]."""
    clean = []
    for value in values:
        if low <= value <= high:
            clean.append(value)
    return clean


def describe_trials(trials):
    """Return one readable line about a list of trial counts."""
    return (
        f"{len(trials)} sessions, "
        f"mean {compute_mean(trials):.2f}, "
        f"min {min(trials)}, max {max(trials)}"
    )


if __name__ == "__main__":
    sample = [10, 20, 30, -5, 120]
    cleaned = filter_valid(sample)
    print(f"Raw:     {sample}")
    print(f"Cleaned: {cleaned}")
    print(f"Mean:    {compute_mean(cleaned):.2f}")
    print(f"Trials:  {describe_trials([288, 280, 286])}")
