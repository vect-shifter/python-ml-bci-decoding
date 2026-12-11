"""One synthetic EEG tensor, every axis and reshape a BCI pipeline needs.

Shape is (trials, channels, time) = (288, 22, 985), the layout used from
Phase 3 onwards. Run it, then change the numbers and run it again.
"""

import numpy as np

TRIALS, CHANNELS, SAMPLES = 288, 22, 985
SAMPLING_RATE = 250.0

rng = np.random.default_rng(42)
X = rng.normal(loc=0.0, scale=15.0, size=(TRIALS, CHANNELS, SAMPLES))

print(f"Synthetic EEG, shape {X.shape} = {TRIALS} trials, {CHANNELS} channels,")
print(f"{SAMPLES} samples per trial at {SAMPLING_RATE:.0f} Hz "
      f"({SAMPLES / SAMPLING_RATE:.3f} s per trial).")
print(f"Values drawn from a normal distribution with a standard deviation of 15.")
print()

print("The same data, five reductions, five different questions:")
print()
print(f"{'Operation':<34} | {'Shape':<16} | Meaning")
print("-" * 92)

rows = [
    ("X.mean(axis=0)", X.mean(axis=0), "grand average across trials, one ERP per channel"),
    ("X.mean(axis=1)", X.mean(axis=1), "channel average, one trace per trial"),
    ("X.var(axis=2)", X.var(axis=2), "variance over time, one power value per trial and channel"),
    ("X.mean(axis=(0, 2))", X.mean(axis=(0, 2)), "one overall voltage per electrode"),
    ("X.max(axis=(1, 2))", X.max(axis=(1, 2)), "largest sample per trial"),
]
for label, value, meaning in rows:
    print(f"{label:<34} | {str(value.shape):<16} | {meaning}")
print()

print("Axis 0 is the one that disappeared in the first row. That is the rule:")
print("the axis you name is the axis that the output no longer has.")
print()

print("keepdims=True keeps that axis as a length of 1, so the result still")
print("broadcasts against the original:")
print()

car = X.mean(axis=1, keepdims=True)
X_car = X - car
print(f"  X.mean(axis=1, keepdims=True)  shape {car.shape}")
print(f"  X - car                         shape {X_car.shape}")
print(f"  largest remaining channel mean: {np.abs(X_car.mean(axis=1)).max():.2e}")
print()

mean_t = X.mean(axis=2, keepdims=True)
std_t = X.std(axis=2, keepdims=True)
X_norm = (X - mean_t) / std_t
print("Per-trial, per-channel z-score over time:")
print(f"  mean over time, keepdims        shape {mean_t.shape}")
print(f"  z-scored tensor                 shape {X_norm.shape}")
print(f"  mean of the whole tensor:       {X_norm.mean():.2e}")
print(f"  std of the whole tensor:        {X_norm.std():.3f}")
print("  Per-trial stds are all 1.0, so the global std is 1.0 as well.")
print()

print("Reshapes and axis swaps, for the libraries downstream:")
print()

flat = X.reshape(X.shape[0], -1)
time_first = np.transpose(X, (0, 2, 1))
four_d = X[:, np.newaxis, :, :]

print(f"  X.reshape(X.shape[0], -1)       shape {flat.shape}")
print(f"  np.transpose(X, (0, 2, 1))      shape {time_first.shape}")
print(f"  X[:, np.newaxis, :, :]          shape {four_d.shape}")
print()

print("Why reshape is wrong for swapping axes:")
wrong = X.reshape(TRIALS, SAMPLES, CHANNELS)
print(f"  X.reshape({TRIALS}, {SAMPLES}, {CHANNELS}) has the same shape as the")
print("  transpose, but the numbers sit in different places.")
print(f"  X[0, :4, 0]        -> {np.round(X[0, :4, 0], 3)}")
print(f"  transpose[0, 0, :4] -> {np.round(time_first[0, 0, :4], 3)}")
print(f"  reshape[0, 0, :4]   -> {np.round(wrong[0, 0, :4], 3)}")
print("  The transpose row is four channels at one moment. The reshape row is")
print("  four consecutive samples of a single channel. They are different")
print("  quantities, so reshape copies the layout but loses the meaning.")
print()

print("Memory: a reshape or transpose is a view, so it costs nothing.")
print(f"  buffer of X: {X.nbytes / 1e6:.2f} MB")
print(f"  flat shares memory with X:    {np.shares_memory(X, flat)}")
print(f"  transpose shares memory with X: {np.shares_memory(X, time_first)}")
print()

print("Flattening does not invent information. A (288, 21670) table is the")
print("same 6.3 million numbers, laid out so that a model can treat each trial")
print("as one row.")
