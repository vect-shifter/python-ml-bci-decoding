# L1.3: Broadcasting

**Phase 1: NumPy and Scientific Python** | Roadmap ID: `L1.3` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** the three broadcasting rules, `reshape(-1, 1)`, per-column and per-row normalisation without loops, the square-array trap
**Expected output:** `normalize_loop_free.py` printing a shape table and two normalisations, and ten solved checks in `exercises.py`
**Requires:** [L1.2 Indexing, slicing and copies](../lecture-02-indexing-slicing-and-copies/notes.md). You need shapes, axes, and slices.
**Next:** [L1.4 Axes, reductions and reshaping](../lecture-04-axes-reductions-and-reshaping/notes.md)

## What this lecture is

How NumPy does arithmetic between arrays of different shapes without a loop and
without copying either array. The rules are short, three lines, but they decide
whether your normalisation works or raises an error, and on square arrays they can
let a wrong line through without any error at all. The output prints a shape table
where four pairs work and two raise, then centres and standardises a matrix both
ways and shows what the missing `reshape(-1, 1)` actually does.

## Why we do it now

Normalisation is the first step of every pipeline in the rest of the course.
Standardising columns is feature scaling for Phase 2. Standardising channels is
common preprocessing for EEG. Both are one line with broadcasting, and both are
subtly wrong if you get the axis wrong.

There is a second reason. Broadcasting is how NumPy avoids memory. Subtracting a
22-number channel mean from a `(288, 22, 985)` recording could copy the mean 288
times, and it does not. One small array is stretched on the fly. The same trick
makes the difference between a pipeline that fits in RAM and one that does not.

## What you can do after this lecture

- State the three rules and apply them to any pair of shapes.
- Predict the output shape, or say that NumPy will raise.
- Explain what `-1` means in `reshape(-1, 1)`.
- Standardise columns with `axis=0` and rows with `axis=1`, without a loop.
- Explain why a square array hides a wrong axis, and how to check for it.
- Build a pairwise table, `(m,) + (n,)` to `(m, n)`, in one line.

## Where it leads

L1.4 goes further into axes and reshaping, including the `(trials, channels, time)`
layout that Phase 3 uses. Phase 2 relies on column-wise scaling, which is
broadcasting with `axis=0`, and on the fact that `StandardScaler` does exactly the
arithmetic in this lecture. Phase 4 subtracts a channel mean from covariance
matrices, which is broadcasting with a different axis again.

---

## Part 1: The simplest case you already used

```python
import numpy as np

arr = np.array([10, 20, 30])
print(arr + 5)     # [15 25 35]
```

`5` is a scalar, shape `()`. NumPy treats it as if it were `[5, 5, 5]` and adds
element by element. Nothing was copied: the single number is reused.

That is broadcasting in miniature. The general case is the same idea with arrays
that have more than zero dimensions.

```python
temps = np.array([[20.0, 21.0], [22.0, 23.0]])   # shape (2, 2)
offsets = np.array([0.5, 1.5])                  # shape (2,)
print(temps + offsets)
```

```text
[[20.5 22.5]
 [22.5 24.5]]
```

`offsets` was added to every row. Shape `(2,)` lined up with the last axis of
`(2, 2)`, so column 0 got 0.5 and column 1 got 1.5.

## Part 2: The three rules

When NumPy sees `A + B`, `A - B`, `A * B`, `A / B`, or a comparison, it applies
these rules in order.

**Rule 1. Pad the shorter shape on the left.** If the two have different numbers
of dimensions, add `1`s to the left of the shorter one until they match.

```text
(4, 3) and (3,)   ->   (4, 3) and (1, 3)
```

**Rule 2. Compare the dimensions from right to left.** A pair of dimensions is
compatible if they are equal, or if one of them is `1`.

```text
(4, 3)
(1, 3)    3 matches 3, and 4 against 1 is allowed
```

**Rule 3. Stretch the `1`s.** Any dimension of size `1` repeats to match the other
array. If a pair differs and neither is `1`, NumPy raises
`ValueError: operands could not be broadcast together`.

### The shape table

| Shape A | Shape B | Padded B | Result |
| :--- | :--- | :--- | :--- |
| `(4, 3)` | `(3,)` | `(1, 3)` | `(4, 3)` |
| `(4, 3)` | `(4,)` | `(1, 4)` | error, `3` against `4` |
| `(4, 3)` | `(4, 1)` | `(4, 1)` | `(4, 3)` |
| `(3, 1)` | `(1, 4)` | `(1, 4)` | `(3, 4)` |
| `(288, 22, 985)` | `(288, 22, 1)` | same | `(288, 22, 985)` |
| `(2, 3)` | `(3, 2)` | same | error, both axes differ |

Read the second row twice. It is the one that surprises people. You have a
`(4, 3)` matrix and four numbers, one per row, and you want to subtract each
number from its row. NumPy pads `(4,)` to `(1, 4)`, compares `3` with `4`, and
raises. The numbers you have are row values, but NumPy lines up the last axis.

The fix is a reshape, not a loop.

## Part 3: `reshape(-1, 1)`

```python
X = np.array([
    [1.0, 2.0, 3.0],
    [10.0, 20.0, 30.0],
    [100.0, 200.0, 300.0],
    [4.0, 5.0, 6.0],
])

row_means = X.mean(axis=1)          # shape (4,)
X - row_means                       # ValueError

X_centered = X - row_means.reshape(-1, 1)   # works
```

`reshape(-1, 1)` means "one column, and you work out how many rows". For a
48-element array it gives `(48, 1)`. For our four row means it gives `(4, 1)`.

Now the comparison is:

```text
(4, 3)
(4, 1)     1 stretches to 3, so the result is (4, 3)
```

Each row's mean is subtracted from all three values in that row. That is what row
centring means.

`-1` is not a magic number for rows. It means "infer this dimension from the total
size". You can put it in either position:

```python
a.reshape(-1, 1)   # column vector, (n, 1)
a.reshape(1, -1)   # row vector, (1, n)
```

## Part 4: The trap that square arrays hide

On a non-square matrix, a missing reshape raises and you fix it. On a square
matrix, nothing raises, because the shapes happen to match.

```python
square = np.arange(9, dtype=float).reshape(3, 3)

wrong = square - square.mean(axis=1)                 # silently wrong
right = square - square.mean(axis=1).reshape(-1, 1)  # correct
```

Measured on that exact array:

```text
wrong:
[[-1. -3. -5.]
 [ 2.  0. -2.]
 [ 5.  3.  1.]]

right:
[[-1.  0.  1.]
 [-1.  0.  1.]
 [-1.  0.  1.]]
```

The wrong version centred every **column**, because `(3,)` lined up with the last
axis. Its row sums are `[-9, 0, 9]`. The right version has row sums of zero, which
is the definition of row centring.

The habit that catches this: after centring, check the right axis.

```python
Xc = X - X.mean(axis=1, keepdims=True)
assert np.allclose(Xc.mean(axis=1), 0.0)
```

`keepdims=True` is the cleaner alternative to `reshape(-1, 1)`. It asks the
reduction to keep the axis it collapsed, so `(4, 3)` reduced over `axis=1` becomes
`(4, 1)` instead of `(4,)`. L1.4 covers it properly, and it is the form to prefer
once you are used to it.

## Part 5: Lecture output, normalisation without loops

Create `normalize_loop_free.py`. The two functions:

```python
def normalize_columns(X):
    """Standardise each column to mean 0 and std 1."""
    col_mean = X.mean(axis=0)   # shape (n_cols,)
    col_std = X.std(axis=0)
    return (X - col_mean) / col_std


def normalize_rows(X):
    """Standardise each row to mean 0 and std 1."""
    row_mean = X.mean(axis=1).reshape(-1, 1)   # shape (n_rows, 1)
    row_std = X.std(axis=1).reshape(-1, 1)
    return (X - row_mean) / row_std
```

Then a shape table that actually tries each pair, so the errors are demonstrated
rather than described:

```python
for shape_a, shape_b in shape_pairs:
    a = np.zeros(shape_a)
    b = np.zeros(shape_b)
    try:
        result = (a + b).shape
    except ValueError:
        result = "ValueError, not broadcastable"
```

Run it:

```bash
python normalize_loop_free.py
```

```text
Rule 1: pad the shorter shape on the left, then compare right to left.

shape A              | shape B          | result
----------------------------------------------------------
(4, 3)               | (3,)             | (4, 3)
(4, 3)               | (4,)             | ValueError, not broadcastable
(4, 3)               | (4, 1)           | (4, 3)
(3, 1)               | (1, 4)           | (3, 4)
(288, 22, 985)       | (288, 22, 1)     | (288, 22, 985)
(2, 3)               | (3, 2)           | ValueError, not broadcastable

X has shape (5, 4) and the values below are temperatures, not features.
[[53.66 37.52 59.01 61.29]
 [26.59 34.37 51.53 46.21]
 [49.8  39.76 60.55 59.33]
 [50.79 63.53 55.61 39.69]
 [54.43 38.49 60.54 49.4 ]]

normalize_columns: mean over axis=0 has shape (4,)
  column means after normalising: [ 0.  0. -0. -0.]
  column stds  after normalising: [1. 1. 1. 1.]

normalize_rows: mean over axis=1, reshaped to (-1, 1), has shape (5, 1)
  row means after normalising:    [-0. -0.  0.  0.  0.]
  row stds  after normalising:    [1. 1. 1. 1. 1.]

What goes wrong without the reshape:
  X shape (5, 4), row_means shape (5,)
  ValueError: operands could not be broadcast together with shapes (5,4) (5,)
  NumPy padded (5,) to (1, 5). The last dimensions 4 and 5 do not match.
  On a square array it would not raise at all. It would quietly centre
  the wrong axis.

A square array hides the bug. Square is:
[[0. 1. 2.]
 [3. 4. 5.]
 [6. 7. 8.]]
Subtracting row means without reshape gives:
[[-1. -3. -5.]
 [ 2.  0. -2.]
 [ 5.  3.  1.]]
Subtracting with reshape(-1, 1) gives:
[[-1.  0.  1.]
 [-1.  0.  1.]
 [-1.  0.  1.]]
Every row of the correct version sums to zero, which is what row centring
means. The wrong version centred every column instead: its column sums are
[ 6.  0. -6.] and its row sums are [-9.  0.  9.].

An EEG-shaped example, 288 trials x 22 channels x 985 samples:
  eeg shape (288, 22, 985), means reshaped to (1, 22, 1)
  centred shape (288, 22, 985)
  largest channel mean after centring: 2.78e-17
```

### Reading the output

The means print as `0.` and `-0.` because floating point subtraction leaves a
residual of about `1e-17`, not an exact zero. The `-0.` is a real value, just a
negative zero. This is why every numerical check in this course uses
`np.allclose(..., atol=...)` rather than `== 0.0`.

The EEG section is the payoff. One `(1, 22, 1)` array of channel means is
subtracted from 6.3 million numbers, and the shape is unchanged. The largest
remaining channel mean is `2.78e-17`, which is floating point zero.

If you had written a loop over trials, it would be 288 iterations of the same
subtraction, and it would be wrong in a different way: easy to get the index
order backwards, and slow.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `operands could not be broadcast together with shapes (5,4) (5,)` | Row values lined up with columns | `.reshape(-1, 1)` or `axis=1, keepdims=True` |
| Score improves for no reason on a square matrix | Wrong axis centred, silently | Check the mean along the axis you expect to be zero |
| `ValueError: cannot reshape` | Element count does not fit | Use `-1` in one axis only |
| Result has a surprise extra dimension | A `1` was stretched in the wrong place | Print `.shape` at every step |
| `(n,)` against `(n, 1)` gives `(n, n)` | Both are "1" in the other axis | Reshape deliberately, never assume |
| Division by zero, NaNs appear | A constant column has std 0 | Guard: `std[std == 0] = 1` |
| Means are `-0.` instead of `0.` | Floating point residual | Compare with `np.allclose` |

The fifth row is worth a moment. `(n,) + (n, 1)` broadcasts to `(n, n)`, because
the row vector and the column vector both stretch. That is how the pairwise sum
table in the exercises works, and it is also how people accidentally allocate a
million-element matrix.

## Part 7: Checkpoint

```text
[ ] You can state the three rules in order
[ ] You can predict the shape for each row of the table
[ ] You know why (4, 3) + (4,) raises
[ ] You can explain what -1 means in reshape(-1, 1)
[ ] You can standardise columns and rows without a loop
[ ] You know why a square matrix hides the wrong axis
[ ] You can build a pairwise table with reshape(-1, 1)
[ ] normalize_loop_free.py prints the output shown above
[ ] exercises.py prints 10/10 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and ten checks:

```bash
python exercises.py
```

1. **Predict shapes.** Fill in four results, or the string `"ERROR"` for the pair
   that cannot broadcast. One of them is an EEG shape.
2. **Row offsets.** Write `subtract_row_offsets(mat, row_offsets)` using
   `.reshape(-1, 1)` and confirm each row loses exactly its own offset.
3. **Both normalisers.** Write `normalize_columns` and `normalize_rows` and confirm
   that the correct axis has mean 0 and standard deviation 1.
4. **Pairwise sum.** Turn two 1D arrays of length 3 and 4 into the `(3, 4)` table
   `out[i, j] = a[i] + b[j]`, in one line.

Two more with no automatic check:

- Time `normalize_rows` on a `(288, 22, 985)` array against the same operation
  written as two nested loops over trials and channels. Report both times and
  explain the difference. You only need to loop over the first two axes, because
  the time axis is handled by broadcasting.
- Take a column with zero variance, for example a constant channel in an EEG
  array, and run `normalize_columns` on it. Record what NumPy produces, then add
  the guard `std[std == 0] = 1` and rerun. Explain why a silent NaN is worse than
  a warning.

## Part 9: What comes next

L1.4 is about axes and reshaping: `axis=0` versus `axis=1` on any number of
dimensions, `keepdims`, and turning a `(288, 22, 985)` recording into a
`(288, 21670)` feature table and back. It is the lecture that makes the EEG shape
feel natural rather than intimidating.
