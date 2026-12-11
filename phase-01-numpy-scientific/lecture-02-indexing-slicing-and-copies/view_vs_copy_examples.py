"""Six ways to take a piece out of an array, and which of them share memory."""

import numpy as np

# Built from a literal so that `a` owns its buffer. An array made with
# np.arange(12).reshape(3, 4) is itself a view of the arange result, which
# makes the `.base` column confusing on the first read.
a = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

print("The array a:")
print(a)
print()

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

print()
print("A chained slice still shares memory with the original:")
c = a[1:3][0:1]
print(f"  c = a[1:3][0:1]   shares {np.shares_memory(a, c)}   base is a: {c.base is a}")
print("  Chained slices can hide the original, so test with np.shares_memory.")
print()

print("The silent bug, step by step:")
original = np.array([10, 20, 30, 40, 50])
window = original[1:4]
print(f"  start          {original}")
window[0] = 999
print(f"  after b[0]=999 {original}   <- the original changed")
print(f"  b.base is a    {window.base is original}")
print()

print("The same code with .copy():")
original = np.array([10, 20, 30, 40, 50])
window = original[1:4].copy()
window[0] = 999
print(f"  after b[0]=999 {original}   <- the original is untouched")
print(f"  b.base is a    {window.base is original}")
print()

print("What taking a piece out costs:")
big = np.zeros((288, 22, 985))
view = big[:100]
copy = big[:100].copy()
print(f"  view of 100 trials:  {view.nbytes / 1e6:8.2f} MB, {0.0:5.2f} MB new")
print(f"  copy of 100 trials:  {copy.nbytes / 1e6:8.2f} MB, {copy.nbytes / 1e6:5.2f} MB new")
print("  Python hands back the view instantly. The copy has to allocate and fill.")
