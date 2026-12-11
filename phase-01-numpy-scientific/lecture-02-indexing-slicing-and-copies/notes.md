# L1.2: Indexing, Slicing and Copies

**Phase 1: NumPy and Scientific Python** | Roadmap ID: `L1.2` | ~2.5 hours (1 hour reading, 1.5 hours hands-on)

**Topics:** 2D indexing, slices with a step, boolean masks, fancy indexing, views versus copies, `np.shares_memory`, when `.copy()` is mandatory
**Expected output:** `view_vs_copy_examples.py` printing six operations and whether each shares memory, and eleven solved checks in `exercises.py`
**Requires:** [L1.1 NumPy arrays and lists](../lecture-01-numpy-arrays-vs-lists/notes.md). You need `shape`, `dtype`, and vectorised arithmetic.
**Next:** [L1.3 Broadcasting](../lecture-03-broadcasting/notes.md)

## What this lecture is

How to take a piece out of an array, and the one behaviour that silently corrupts
data: a slice is a window into the original, not a new array. The lecture covers
the four ways to index (single element, slice, boolean mask, list of indices),
then runs all of them and prints which ones share memory. The output is a table
where three rows say `VIEW, edits reach a` and three say `COPY, independent`, and
you have to know which is which before you write to anything.

## Why we do it now

Every pipeline you write from here touches pieces of arrays. Epoching cuts a
recording into trials. Cross-validation picks rows by index. Preprocessing
overwrites one channel. In all three, whether you are holding a view or a copy
decides whether the change lands where you intended.

The specific bug this lecture prevents looks like this: you cut the first 100
trials out of a recording, standardise them, and continue. The standardisation
wrote straight back into the recording, because the cut was a view. Nothing
crashed, the numbers look plausible, and the test set has been contaminated. You
met this idea in L2.7 as leakage. This is the mechanism underneath it.

The second reason is memory. A view costs nothing and a copy costs its full size.
On the EEG array from L1.1, a 100-trial slice is 17 MB either way, and one of those
allocsations is free.

## What you can do after this lecture

- Read and write `m[row, col]`, rows, columns, and rectangular sub-blocks.
- Slice with a step, and slice in reverse.
- Select with a boolean mask and with a list of indices, and say what shape comes
  back.
- Predict whether a given operation returns a view or a copy.
- Test it with `np.shares_memory`, and explain why `.base` can mislead.
- Write a function that modifies a piece of an array without touching the input.

## Where it leads

L1.3 explains how NumPy combines arrays of different shapes, which only works
because shapes are cheap to describe. L1.4 reshapes EEG data between
`(trials, channels, time)` and flat feature tables, and the same view-or-copy
question decides whether that reshape costs memory. Phase 3 epochs real
recordings, where a missing `.copy()` corrupts the raw data.

---

## Part 1: Two and three dimensions

```python
import numpy as np

m = np.array([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 100, 110, 120],
])
```

Indices are `(row, column)`:

```python
m[0, 1]        # 20                    one element
m[1, :]        # [50 60 70 80]         all of row 1
m[:, 0]        # [10 50 90]            all of column 0
m[0:2, 1:3]    # [[20 30], [60 70]]    a 2 by 2 block
```

Use the comma form, `m[1, 2]`, not `m[1][2]`. They agree for dense arrays, but the
comma form works on any number of dimensions and is one operation rather than two.

`:` means "everything in this dimension", and it combines with steps:

```python
m[:, ::2]      # every second column
m[::-1, :]     # rows in reverse order
m[1:, 1:]      # drop the first row and the first column
```

For a three-dimensional EEG array the same rules apply, one axis at a time:

```python
eeg[trial, channel, sample]      # one number
eeg[0, :, :]                     # trial 0, all channels, all samples
eeg[:, :, 200:400]               # every trial, a 200-sample window
```

That last line is how you cut a time window for a decoder. On a big array it is
also how you accidentally create a view and then write into it.

## Part 2: Boolean masks and fancy indexing

A comparison on an array produces an array of `True` and `False`:

```python
m > 50
# [[False False False False]
#  [False  True  True  True]
#  [ True  True  True  True]]
```

Use that mask to select:

```python
m[m > 50]           # [60 70 80 90 100 110 120], always 1D
```

The result is one-dimensional, because the selected values do not form a rectangle.
This is the standard way to filter or clean data:

```python
good_samples = eeg[eeg < 150]          # drop amplifier spikes
```

A list of indices selects along the first axis and is called fancy indexing:

```python
m[[0, 2]]           # rows 0 and 2, shape (2, 4)
m[[2, 0, 1]]        # rows reordered
m[m[:, 0] > 40]     # rows whose first value is above 40
```

Fancy indexing can do things a slice cannot, because a slice only takes a
contiguous run. It can also reorder or repeat rows, which is how you shuffle trials
before a test.

## Part 3: A slice is a window, not a new array

This is the part that matters.

In Python, `lst[1:4]` copies. In NumPy, `arr[1:4]` returns a view: a small object
holding a pointer into the original buffer, an offset, and a stride. No numbers are
copied.

```python
a = np.array([10, 20, 30, 40, 50])
b = a[1:4]
b[0] = 999

print(a)             # [ 10 999  30  40  50]
print(b.base is a)   # True
```

`b` and `a` share the same bytes. Writing through `b` writes into `a`.

NumPy does this on purpose. On a 2 GB recording, `raw[:10]` would otherwise copy
200 MB just to look at the first ten trials. Views make slicing free, and the cost
is that you have to know when you are holding one.

### The fix

```python
a = np.array([10, 20, 30, 40, 50])
b = a[1:4].copy()
b[0] = 999

print(a)             # [10 20 30 40 50], unchanged
print(b.base is a)   # False
```

Copy when you intend to write. Reading from a view is fine, and it is the common
case.

## Part 4: Which operation gives which

| Operation | Example | Result | Shares memory |
| :--- | :--- | :---: | :---: |
| Basic slice | `a[1:4]`, `m[:, 0]` | view | yes |
| Transpose | `m.T` | view | yes |
| Reshape, contiguous data | `a.reshape(2, 6)` | view | yes |
| `.copy()` | `a[1:4].copy()` | copy | no |
| Boolean mask | `a[a > 20]` | copy | no |
| Fancy index | `a[[0, 2, 4]]` | copy | no |
| Arithmetic | `a * 2` | copy | no |
| `.astype(...)` | `a.astype(np.float32)` | copy | no |

The pattern is clear once you see it. If NumPy can describe the piece with a
pointer, an offset, and a stride, it hands back a view. If the elements are not
evenly spaced, as with a mask or an index list, it has to gather them, so it copies.

### How to check

```python
np.shares_memory(a, b)    # True or False, works for any pair
```

Prefer this over `b.base is a`. Consider a chained slice:

```python
c = a[1:3][0:1]
```

`c.base` may point at `a` directly, or at an intermediate object, depending on the
version and the case. `np.shares_memory` looks at the actual buffers and answers
the question you meant to ask.

## Part 5: Lecture output, the six cases

Create `view_vs_copy_examples.py`:

```python
"""Six ways to take a piece out of an array, and which of them share memory."""

import numpy as np

# Built from a literal so that `a` owns its buffer. An array made with
# np.arange(12).reshape(3, 4) is itself a view of the arange result, which
# makes the `.base` column confusing on the first read.
a = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

examples = [
    ("1. Basic 2D slice a[:2, 1:3]", a[:2, 1:3]),
    ("2. Explicit .copy()", a[:2, 1:3].copy()),
    ("3. Transpose a.T", a.T),
    ("4. Reshape a.reshape(2, 6)", a.reshape(2, 6)),
    ("5. Boolean mask a[a > 5]", a[a > 5]),
    ("6. Fancy index a[[0, 2]]", a[[0, 2]]),
]

print(f"{'Operation':<32} | {'Shares?':<8} | {'base is a':<10} | Kind")
print("-" * 76)
for label, piece in examples:
    shares = np.shares_memory(a, piece)
    base_is_a = piece.base is a
    kind = "VIEW, edits reach a" if shares else "COPY, independent"
    print(f"{label:<32} | {str(shares):<8} | {str(base_is_a):<10} | {kind}")
```

The full script in this folder also walks through the silent bug and measures what
a slice costs. Run it:

```bash
python view_vs_copy_examples.py
```

```text
The array a:
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]

Operation                        | Shares?  | base is a  | Kind
----------------------------------------------------------------------------
1. Basic 2D slice a[:2, 1:3]     | True     | True       | VIEW, edits reach a
2. Explicit .copy()              | False    | False      | COPY, independent
3. Transpose a.T                 | True     | True       | VIEW, edits reach a
4. Reshape a.reshape(2, 6)       | True     | True       | VIEW, edits reach a
5. Boolean mask a[a > 5]         | False    | False      | COPY, independent
6. Fancy index a[[0, 2]]         | False    | False      | COPY, independent

A chained slice still shares memory with the original:
  c = a[1:3][0:1]   shares True   base is a: True
  Chained slices can hide the original, so test with np.shares_memory.

The silent bug, step by step:
  start          [10 20 30 40 50]
  after b[0]=999 [ 10 999  30  40  50]   <- the original changed
  b.base is a    True

The same code with .copy():
  after b[0]=999 [10 20 30 40 50]   <- the original is untouched
  b.base is a    False

What taking a piece out costs:
  view of 100 trials:     17.34 MB,  0.00 MB new
  copy of 100 trials:     17.34 MB, 17.34 MB new
  Python hands back the view instantly. The copy has to allocate and fill.
```

### Reading the output

The three views are all describable by a stride: a rectangular block, a flipped
axis, a reshaped buffer. The three copies all gather elements that are not evenly
spaced, or explicitly allocate.

The middle section is the reason the lecture exists. One line, `window[0] = 999`,
changed a different variable. In a notebook you would look at `window`, see 999,
and conclude everything worked.

The last two lines explain why NumPy chose this design. The view is free; the copy
had to allocate and fill 17 MB. On a full recording the copy is 50 MB, and on a
nine-subject study it is the difference between running and not running.

## Part 6: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Changing a slice changed the original | Slices are views | `.copy()` before writing |
| `.reshape` raises `ValueError: cannot reshape array of size 12 into shape (5, 3)` | Wrong element count | Match the size, or use `-1` in one axis |
| Masked result is 1D when you wanted 2D | A mask flattens | `np.where` or keep the mask as rows |
| `b.base is a` is False but edits still appear | Intermediate view in a chain | Use `np.shares_memory` |
| Index error on `m[0, 4]` | Columns are 0 to 3 | Remember Python is 0-based |
| Fancy index returns a copy, so edits vanish | It gathered the rows | Write back: `a[idx] = new_values` |
| Negative step produced an unexpected order | `[::-1]` reverses | Print the first few values to confirm |

## Part 7: Checkpoint

```text
[ ] You can take a row, a column, and a rectangular block with one expression
[ ] You can slice with a step and in reverse
[ ] You can select with a mask and say why the result is 1D
[ ] You can select and reorder rows with an index list
[ ] You can predict view or copy for the eight rows of the table
[ ] You know that np.shares_memory is safer than .base
[ ] You can write a function that edits a copy and leaves the input alone
[ ] view_vs_copy_examples.py prints the table shown above
[ ] exercises.py prints 11/11 PASS
```

## Part 8: Exercises

The folder contains `exercises.py` with four exercises and eleven checks:

```bash
python exercises.py
```

1. **Rows, columns, blocks.** From a 4 by 4 array, take row 2, column 3, and the
   centre 2 by 2 block.
2. **Mask.** Keep every value at least 10 and confirm the result is one-dimensional
   with seven values.
3. **View or copy.** Set five booleans for a slice, a `.copy()`, a transpose, a
   boolean mask, and fancy indexing. The checker compares each to the truth.
4. **Safe edit.** Write `safe_zero_first_col(mat)` that returns a new array with
   column 0 zeroed. The checker verifies the output and also verifies that the
   input is unchanged, which is the part that catches a missing `.copy()`.

Two more with no automatic check:

- Standardise the first 50 rows of a 200 by 30 array. Do it once with a plain
  slice and once with `.copy()`, then check whether the parent array changed.
  Print the mean of the parent before and after.
- Time `np.shares_memory` against a manual check on 1000 random slices. The
  function is doing bookkeeping, not comparing bytes, so it should be fast enough
  to call in a loop. Confirm that it is.

## Part 9: What comes next

L1.3 is broadcasting: how NumPy adds a `(288, 22)` array to a `(22,)` array without
a loop, and why the rule produces an error instead of guessing when shapes do not
line up. It is the tool that makes per-channel normalisation one line, and the
source of some of the strangest error messages you will meet.
