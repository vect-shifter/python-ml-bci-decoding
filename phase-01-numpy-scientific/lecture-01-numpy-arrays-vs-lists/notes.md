# L1.1: NumPy Arrays and Lists

**Phase 1: NumPy and Scientific Python** | Roadmap ID: `L1.1` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** why lists are wrong for numbers, `shape` and `dtype`, contiguous memory, vectorisation, measured speed and memory
**Expected output:** `numpy_benchmark.py` printing a memory and speed table, and seven solved checks in `exercises.py`
**Requires:** [L0.5 Functions and modules](../../phase-00-python-foundations/lecture-05-functions-and-modules/notes.md). You need to write a function, import a module, and read a traceback.
**Next:** [L1.2 Indexing, slicing and copies](../lecture-02-indexing-slicing-and-copies/notes.md)

## What this lecture is

The container that every later lecture uses. A Python list is a general box that
can hold anything, and it is the wrong tool for a million numbers. A NumPy array
holds one type of number, packed side by side in memory, and it does arithmetic on
all of them at once. This lecture measures the difference instead of claiming it:
memory, speed, and the shape of an EEG recording in megabytes. The output is a
table you run yourself, with numbers from your own machine.

## Why we do it now

Everything after this point is arrays. Speech, images, and EEG all arrive as
blocks of numbers with a shape, and every operation in the rest of the course,
filtering, epoching, scaling, matrix multiplication, assumes you can think in
shapes and slices. A student who is shaky here will spend Phase 3 copying code
without knowing what it does.

There is also a practical reason. The course targets an 8 GB laptop. A single
motor imagery recording is 288 trials of 22 channels of about 1000 samples, which
is 6.3 million numbers. As 64-bit floats that is 50 MB, and as Python floats it is
200 MB. One file is fine. Ten subjects with two sessions each is not, and the
difference between the two containers is the difference between working and
swapping.

## What you can do after this lecture

- Explain why `[1, 2, 3] * 2` repeats and `np.array([1, 2, 3]) * 2` multiplies.
- Read `shape`, `dtype`, and `nbytes` off any array and say what they mean.
- Choose between `float64` and `float32` with a reason.
- Convert a loop that touches every element into one vectorised expression.
- Estimate the memory an EEG array will need before loading it.
- Explain what "contiguous" means and why it makes the CPU faster.

## Where it leads

L1.2 is about pulling pieces out of an array, including the difference between a
view and a copy, which is where beginners silently corrupt their data. L1.3
broadcasting explains how NumPy adds arrays of different shapes without a loop.
Phase 2 assumes all of it, and Phase 3 is where arrays get big enough that the
`float32` decision in this lecture starts to matter.

---

## Part 1: The list is not doing what you think

```python
lst = [1, 2, 3, 4, 5]
print(lst * 2)
```

```text
[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
```

The list was repeated, not multiplied. That is what `*` means for a sequence in
Python: repeat it. For a string, `"ab" * 2` is `"abab"`. The same rule applies.

With a NumPy array:

```python
import numpy as np

arr = np.array([1, 2, 3, 4, 5])
print(arr * 2)
```

```text
[ 2  4  6  8 10]
```

Every element was doubled. The difference is not cosmetic. It is the difference
between a container and a number type.

A Python list stores *references* to objects. Each object knows its own type,
carries a reference count, and lives wherever the allocator put it. A NumPy array
stores the numbers themselves, of one type, in one block.

## Part 2: `shape`, `dtype`, `nbytes`

Three attributes answer most questions you will have about an array:

```python
arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

print(arr.shape)     # (4,)      one dimension, four elements
print(arr.dtype)     # float64   every element is a 64-bit float
print(arr.nbytes)    # 32        four elements at 8 bytes each
```

### `shape` is the important one

`shape` is a tuple, one number per dimension. An EEG block is usually
`(trials, channels, samples)`, for example `(288, 22, 985)`. Read it out loud as
"288 trials, each with 22 channels of 985 samples". Almost every bug in scientific
Python is a shape bug, so printing `shape` is the first thing to do when something
fails.

A one-dimensional array has a trailing comma in its shape, `(4,)`. That comma is
not a typo: `(4)` is just the number four in parentheses, while `(4,)` is a tuple
with one element. The distinction matters when you pass shapes to functions.

### `dtype` decides the memory

| dtype | Bytes per number | Range and precision |
| :--- | :---: | :--- |
| `int64` | 8 | whole numbers, about plus or minus 9e18 |
| `float64` | 8 | about 15 significant digits, the default |
| `float32` | 4 | about 7 significant digits, half the memory |
| `bool` | 1 | `True` or `False` |
| `complex128` | 16 | two float64 values, used in FFTs |

Every element in an array has the same `dtype`. That is the constraint that makes
the contiguous layout possible, and it is why you cannot put a string in a float
array without the whole array quietly becoming strings.

NumPy picks `float64` by default, which is right for most work. For a large EEG
dataset held in memory, `float32` halves the footprint and loses precision far
below the noise floor of the amplifier, so it is usually a good trade. Convert late,
after filtering, if you are unsure.

### Constructors worth knowing

```python
np.zeros((3, 4))           # 3 x 4 of 0.0
np.ones(5, dtype=int)      # [1 1 1 1 1]
np.arange(0, 10, 2)        # [0 2 4 6 8]
np.linspace(0.0, 1.0, 5)   # [0.0 0.25 0.5 0.75 1.0]
np.full((2, 3), 7.0)       # 2 x 3 of 7.0
```

`arange` takes a step, `linspace` takes a count. For time axes, `linspace` is
usually what you want, because you know how many samples you need.

## Part 3: Why contiguous memory is faster

```text
Python list of five floats:

  [ ptr ] ---> PyFloat object at 0x7f2a... (type, refcount, value)
  [ ptr ] ---> PyFloat object at 0x7f2b... (type, refcount, value)
  [ ptr ] ---> PyFloat object at 0x7f2c... (type, refcount, value)
  ...

NumPy array of five float64:

  [ 1.0 | 2.0 | 3.0 | 4.0 | 5.0 ]   one block, 40 bytes, no headers
```

A list holds pointers. Following each pointer means a jump to a random address,
and each object carries a header of roughly 24 bytes before its value. A NumPy
array holds the raw values, so element 3 sits exactly 16 bytes after element 1.

Two consequences:

1. **Memory.** Eight bytes per number against roughly 32 bytes per float in a list,
   counting the object header and the pointer. The measured ratio below is 4.0.
2. **Speed.** A loop over a contiguous block can be loaded into the CPU cache in
   chunks and processed with SIMD instructions, several numbers per cycle. A loop
   over scattered objects has to chase pointers and check types on every step.

NumPy does the second part with compiled C. When you write `arr * 2.5`, no Python
bytecode runs per element. One C loop walks the buffer.

## Part 4: Vectorisation

Vectorisation means writing the operation once, on the whole array, and letting
the library loop internally.

```python
# With a loop
out_list = [x * 2.0 + 1.0 for x in numbers]

# Vectorised
out_arr = numbers * 2.0 + 1.0
```

The second line is shorter, and it is faster by a factor you will measure in a
moment. It is also less error-prone: there is no index to get wrong and no
off-by-one at the end.

### The three habits

```python
# Bad: a loop that only does arithmetic
total = 0.0
for value in arr:
    total += value

# Good: a reduction
total = arr.sum()
```

```python
# Bad: building a list then converting
squares = [x ** 2 for x in arr]
squares_arr = np.array(squares)

# Good: one expression
squares_arr = arr ** 2
```

```python
# Bad: an if inside a loop
masked = [x if x > 0 else 0.0 for x in arr]

# Good: np.where and boolean masks
masked = np.where(arr > 0, arr, 0.0)
```

If you find yourself writing `for i in range(len(arr))` to touch elements one at
a time, stop and ask whether the operation has a NumPy form. It almost always
does, and if it does not, the next lecture on boolean masks will show the way.

## Part 5: Lecture output, the benchmark

Create `numpy_benchmark.py`:

```python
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
```

Then the three operations and the table:

```python
t_sum_list = time_fn(lambda: sum(py_list))
t_sum_np = time_fn(lambda: np.sum(np_arr))

t_mul_list = time_fn(lambda: [x * 2.5 for x in py_list])
t_mul_np = time_fn(lambda: np_arr * 2.5)

print(f"{'Metric':<18} | {'Python List':>14} | {'NumPy Array':>14} | {'Advantage':>10}")
print("-" * 66)
print(f"{'Memory (KB)':<18} | {list_bytes/1024:>14.1f} | "
      f"{arr_bytes/1024:>14.1f} | {list_bytes/arr_bytes:>9.1f}x")
```

Run it:

```bash
python numpy_benchmark.py
```

```text
Benchmark, N = 100,000 floats
Metric             |    Python List |    NumPy Array |  Advantage
------------------------------------------------------------------
Memory (KB)        |         3126.0 |          781.2 |       4.0x
Sum (ms)           |          0.534 |          0.085 |       6.3x
Multiply (ms)      |          5.612 |          0.448 |      12.5x
Square (ms)        |          5.355 |          0.432 |      12.4x

The same five numbers in both containers:
  list * 2  -> [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
  array * 2 -> [ 2  4  6  8 10]

One EEG recording, 288 trials x 22 channels x 985 samples:
  float64 array:    49.93 MB
  float32 array:    24.96 MB
  Python list of floats, roughly   199.71 MB

Times shown are the mean of 20 runs on this machine.
```

### Reading the numbers

The memory ratio is exactly 4.0, and it is the one number that will not change
between machines: eight bytes of data plus a pointer and an object header against
eight bytes of plain data. You can predict it before running anything.

The speed ratios will change. On this machine, doubling is 12.5 times faster with
NumPy and summing is 6.3 times faster. Summing gains less because Python's
built-in `sum` is already a tight C loop; it avoids the per-element Python object
creation that a comprehension needs. On a laptop with a slower CPU the ratio grows,
because Python overhead dominates more.

If your machine reports a speedup of 8 or 20 instead of 12, that is normal. What
must hold is the direction and the rough size: memory is about four times smaller,
element-wise arithmetic is around ten times faster.

The EEG estimate is the part to remember. 6.3 million samples is 50 MB as
`float64`, 25 MB as `float32`, and 200 MB as a Python list. Multiply by nine
subjects and two sessions and the list version stops fitting in the RAM you have.

One warning about `sys.getsizeof`. It reports the size of the list object, its
pointer array, and not the objects it points at, which is why the script adds
`N * sys.getsizeof(0.0)` by hand. The `0.0` is the placeholder for the per-element
object cost.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `arr * 2` repeats the array | It is a list, not an array | `np.array(...)` first |
| Every value became a string | The list held mixed types, so `dtype` is `<U...` | Build with `dtype=float` |
| `TypeError: only integer scalar arrays` | Indexing with a float | Indices must be `int` |
| `nbytes` looks half of what you expected | The array is `float32` | Check `dtype` |
| `np.array([])` has shape `(0,)` and breaks later | Empty input | Guard the empty case |
| `arr.sum()` is slower than expected | The array is not contiguous, or is an object array | Check `.flags`, check `.dtype` |
| Results differ from a loop in the last digits | Floating point summation order | Compare with `np.allclose`, not `==` |

## Part 7: Checkpoint

```text
[ ] You can explain why list * 2 repeats and array * 2 multiplies
[ ] You can read shape, dtype and nbytes off any array
[ ] You can estimate the memory of a (288, 22, 985) float64 array
[ ] You can say when float32 is a good idea
[ ] You can rewrite a simple loop as a vectorised expression
[ ] You can explain contiguous memory in one sentence
[ ] numpy_benchmark.py prints a table like the one above
[ ] exercises.py prints 7/7 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and seven checks:

```bash
python exercises.py
```

1. **Memory and dtype.** Build two arrays of 10,000 zeros, one `float64` and one
   `float32`, and confirm the second is exactly half the bytes.
2. **Vectorised z-score.** Write `z_score_1d(arr)` returning `(arr - mean) / std`
   in one line. The checker verifies the mean, the standard deviation, and every
   value against the formula.
3. **Temperature conversion.** Convert Celsius to Fahrenheit on a whole array,
   `F = C * 9 / 5 + 32`, with no loop.
4. **Benchmark.** Time a list comprehension against a vectorised multiply on
   100,000 numbers and return both times plus the speedup. The checker requires a
   speedup above 2, which any machine in the last fifteen years will reach.

Two more with no automatic check:

- Load the same 100,000 numbers as `float32` and repeat the multiply timing. The
  operation should get faster again, because half the bytes move through the cache.
  Measure it and say by how much.
- Write a loop that sums the list, then a loop that sums the array with
  `for value in arr`. Compare both against `sum(...)` and `np.sum(...)`. Explain
  why `for value in arr` is much slower than `np.sum` even though both walk the
  same data.

## Part 9: What comes next

L1.2 takes an array apart: rows, columns, slices with a step, and boolean masks.
It also covers the one behaviour that quietly corrupts data, a slice that is a
view into the original rather than a copy. Everything you build in Phase 3 depends
on knowing which one you have.
