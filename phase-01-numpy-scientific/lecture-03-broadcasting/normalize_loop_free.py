"""Broadcasting: per-column and per-row normalisation with no Python loops."""

import numpy as np

print("Rule 1: pad the shorter shape on the left, then compare right to left.")
print()

shape_pairs = [
    ((4, 3), (3,)),
    ((4, 3), (4,)),
    ((4, 3), (4, 1)),
    ((3, 1), (1, 4)),
    ((288, 22, 985), (288, 22, 1)),
    ((2, 3), (3, 2)),
]

print(f"{'shape A':<20} | {'shape B':<16} | {'result'}")
print("-" * 58)
for shape_a, shape_b in shape_pairs:
    a = np.zeros(shape_a)
    b = np.zeros(shape_b)
    try:
        result = (a + b).shape
    except ValueError:
        result = "ValueError, not broadcastable"
    print(f"{str(shape_a):<20} | {str(shape_b):<16} | {result}")

print()


def normalize_columns(X):
    """Standardise each column to mean 0 and std 1."""
    col_mean = X.mean(axis=0)  # shape (n_cols,), broadcasts across rows
    col_std = X.std(axis=0)
    return (X - col_mean) / col_std


def normalize_rows(X):
    """Standardise each row to mean 0 and std 1."""
    row_mean = X.mean(axis=1).reshape(-1, 1)  # shape (n_rows, 1)
    row_std = X.std(axis=1).reshape(-1, 1)
    return (X - row_mean) / row_std


rng = np.random.default_rng(42)
X = rng.normal(loc=50.0, scale=12.0, size=(5, 4))

print("X has shape", X.shape, "and the values below are temperatures, not features.")
print(np.round(X, 2))
print()

col_norm = normalize_columns(X)
row_norm = normalize_rows(X)

print("normalize_columns: mean over axis=0 has shape", X.mean(axis=0).shape)
print("  column means after normalising:", np.round(col_norm.mean(axis=0), 6))
print("  column stds  after normalising:", np.round(col_norm.std(axis=0), 6))
print()

print("normalize_rows: mean over axis=1, reshaped to (-1, 1), has shape",
      X.mean(axis=1).reshape(-1, 1).shape)
print("  row means after normalising:   ", np.round(row_norm.mean(axis=1), 6))
print("  row stds  after normalising:   ", np.round(row_norm.std(axis=1), 6))
print()

print("What goes wrong without the reshape:")
row_means = X.mean(axis=1)
print(f"  X shape {X.shape}, row_means shape {row_means.shape}")
try:
    X - row_means
except ValueError as exc:
    print("  ValueError: " + str(exc))
print("  NumPy padded (5,) to (1, 5). The last dimensions 4 and 5 do not match.")
print("  On a square array it would not raise at all. It would quietly centre")
print("  the wrong axis.")
print()

square = np.arange(9, dtype=float).reshape(3, 3)
square_row_means = square.mean(axis=1)
wrong = square - square_row_means
right = square - square_row_means.reshape(-1, 1)
print("A square array hides the bug. Square is:")
print(square)
print("Subtracting row means without reshape gives:")
print(np.round(wrong, 3))
print("Subtracting with reshape(-1, 1) gives:")
print(np.round(right, 3))
print("Every row of the correct version sums to zero, which is what row centring")
print("means. The wrong version centred every column instead: its column sums are")
print(f"{np.round(wrong.sum(axis=0), 3)} and its row sums are {np.round(wrong.sum(axis=1), 3)}.")
print()

print("An EEG-shaped example, 288 trials x 22 channels x 985 samples:")
eeg = rng.normal(size=(288, 22, 985))
channel_means = eeg.mean(axis=(0, 2))            # one number per channel
channel_means = channel_means.reshape(1, 22, 1)  # line the axis up
centred = eeg - channel_means
print(f"  eeg shape {eeg.shape}, means reshaped to {channel_means.shape}")
print(f"  centred shape {centred.shape}")
print(f"  largest channel mean after centring: "
      f"{np.abs(centred.mean(axis=(0, 2))).max():.2e}")
