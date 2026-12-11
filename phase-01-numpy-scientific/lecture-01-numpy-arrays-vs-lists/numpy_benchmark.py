"""Same data, two containers. Measures memory and speed, prints a table."""

import sys
import time

import numpy as np

N = 100_000

py_list = [float(i) for i in range(N)]
np_arr = np.arange(N, dtype=np.float64)

# A list holds pointers plus a separate float object per element. A NumPy
# array holds the raw numbers, side by side, with no object per element.
list_bytes = sys.getsizeof(py_list) + N * sys.getsizeof(0.0)
arr_bytes = np_arr.nbytes


def time_fn(fn, repeats=20):
    """Average wall time of one call, in milliseconds."""
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1000.0


t_sum_list = time_fn(lambda: sum(py_list))
t_sum_np = time_fn(lambda: np.sum(np_arr))

t_mul_list = time_fn(lambda: [x * 2.5 for x in py_list])
t_mul_np = time_fn(lambda: np_arr * 2.5)

t_sq_list = time_fn(lambda: [x * x for x in py_list])
t_sq_np = time_fn(lambda: np_arr**2)

print(f"Benchmark, N = {N:,} floats")
print(f"{'Metric':<18} | {'Python List':>14} | {'NumPy Array':>14} | {'Advantage':>10}")
print("-" * 66)
print(
    f"{'Memory (KB)':<18} | {list_bytes / 1024:>14.1f} | "
    f"{arr_bytes / 1024:>14.1f} | {list_bytes / arr_bytes:>9.1f}x"
)
print(
    f"{'Sum (ms)':<18} | {t_sum_list:>14.3f} | {t_sum_np:>14.3f} | "
    f"{t_sum_list / t_sum_np:>9.1f}x"
)
print(
    f"{'Multiply (ms)':<18} | {t_mul_list:>14.3f} | {t_mul_np:>14.3f} | "
    f"{t_mul_list / t_mul_np:>9.1f}x"
)
print(
    f"{'Square (ms)':<18} | {t_sq_list:>14.3f} | {t_sq_np:>14.3f} | "
    f"{t_sq_list / t_sq_np:>9.1f}x"
)
print()

print("The same five numbers in both containers:")
small_list = [1, 2, 3, 4, 5]
small_arr = np.array([1, 2, 3, 4, 5])

print(f"  list * 2  -> {small_list * 2}")
print(f"  array * 2 -> {small_arr * 2}")
print()

# An EEG-shaped example: 288 trials, 22 channels, 985 samples per trial.
trials, channels, samples = 288, 22, 985
shape = (trials, channels, samples)
count = trials * channels * samples

print(f"One EEG recording, {trials} trials x {channels} channels x {samples} samples:")
print(f"  float64 array: {count * 8 / 1e6:8.2f} MB")
print(f"  float32 array: {count * 4 / 1e6:8.2f} MB")
print(f"  Python list of floats, roughly {count * 32 / 1e6:8.2f} MB")
print()
print(f"Times shown are the mean of 20 runs on this machine.")
