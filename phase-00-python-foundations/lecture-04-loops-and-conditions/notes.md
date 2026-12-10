# L0.4: Loops and Conditions

**Phase 0: Python Foundations** | Roadmap ID: `L0.4` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** `if` / `elif` / `else`, `and` / `or` / `not`, indentation, `for` loops, `range()`, `while` loops, `break`, `enumerate`, `zip`
**Expected output:** `fizzbuzz_filter.py` printing FizzBuzz and a cleaned list of readings, and six solved checks in `exercises.py`
**Requires:** [L0.3 Lists, tuples and dictionaries](../lecture-03-lists-tuples-dicts/notes.md). You need list indexing and `.append()`.
**Next:** [L0.5 Functions and modules](../lecture-05-functions-and-modules/notes.md)

## What this lecture is

Up to now every program runs top to bottom, once. This lecture adds two things: the
ability to choose which lines run, and the ability to run a line many times. That
is enough to write almost any data-processing script. The output is
`fizzbuzz_filter.py`, which loops from 1 to 15 and prints a label per number, then
filters a list of sensor readings and keeps only the valid ones.

## Why we do it now

Every later phase is built from these two shapes. Phase 2 loops over folds in
cross-validation. Phase 3 loops over trials to compute a covariance matrix per
trial. Phase 4 loops over subjects and sessions. Without a loop, you would copy the
same three lines once per subject, per session, per channel.

Conditions decide what to do with each item. A trial with a peak above 100
microvolts is rejected. A subject with accuracy below chance is flagged. A reading
outside 0 to 100 is a sensor fault. All three are the same `if` inside a loop.

The order of conditions also matters. FizzBuzz is the standard example: check
"divisible by both" before "divisible by three", or 15 comes out wrong. The same
ordering bug appears in Phase 3 when a broad rejection rule is tested before a
specific one.

## What you can do after this lecture

- Write an `if` / `elif` / `else` chain and predict which branch runs.
- Combine conditions with `and`, `or`, and `not`, and read them out loud.
- Loop over a list, a string, and a `range()`, and accumulate a result.
- Choose `for` when the items are known and `while` when the stopping point is not.
- Use `enumerate()` for the index and `zip()` for two lists side by side.
- Filter a list into a new list without changing the original.

## Where it leads

L0.5 turns the loop body into a function, so the same filter can be called from
five places. Phase 1 replaces the loop over a list with an array operation that
does the same work without a Python-level loop, and the benchmark in L1.1 measures
how much faster that is. You need the loop first to understand what it replaced.

---

## Part 1: Making a decision

An `if` statement runs a block only when a condition is true:

```python
score = 85

if score >= 80:
    print("Grade A")
```

Add `elif` for a second test, and `else` for everything that is left:

```python
score = 74

if score >= 80:
    grade = "A"
elif score >= 65:
    grade = "B"
elif score >= 50:
    grade = "C"
else:
    grade = "F"

print(grade)        # B
```

Python checks from the top and stops at the first true condition. With `score = 74`,
the first test is false, the second is true, `grade` becomes `"B"`, and the
remaining branches are skipped. Rewriting the second condition as `score < 80`
would be redundant: if the first test failed, that is already true.

The else branch is optional. If no condition is true and there is no `else`,
nothing happens. That is fine when the branch is only for a special case.

### `=` versus `==`

This is the most common typo in the lecture:

```python
if score = 80:      # SyntaxError: invalid syntax
if score == 80:     # correct
```

`=` assigns. `==` compares. Python refuses the first form inside an `if`, which is
helpful. It will not refuse it everywhere, so read your conditions once before
running.

## Part 2: Combining conditions

`and` is true only when both sides are true. `or` is true when at least one side
is true. `not` flips a boolean.

```python
age = 20
has_id = True

if age >= 18 and has_id:
    print("Allowed")

score = 105
if score < 0 or score > 100:
    print("Invalid score")
```

Python also allows a chained comparison, which reads like mathematics:

```python
if 0 <= value <= 100:
    print("valid reading")
```

That is the same as `value >= 0 and value <= 100`, written once. It appears
throughout this course, for example `if 8 <= freq <= 12:` to select the mu band.

Two rules that prevent most confusion:

1. **Parenthesise mixed `and` / `or`.** `a or b and c` is `a or (b and c)` because
   `and` binds tighter. If you mean `(a or b) and c`, write the parentheses.
2. **Name the boolean if the condition gets long.** `is_valid = 0 <= value <= 100`
   followed by `if is_valid:` is easier to read than a five-part condition.

Python treats several values as false in a condition: `False`, `None`, `0`, `0.0`,
`""`, and empty containers such as `[]` and `{}`. Everything else is true. This
lets you write `if channels:` to mean "if the list is not empty". It is convenient,
but be explicit when a zero is a real value.

## Part 3: Indentation is the block

Other languages group lines with braces. Python groups them with indentation, and
four spaces is the convention:

```python
for n in [1, 2, 3]:
    print(n)        # inside the loop, runs three times
print("Done")       # outside the loop, runs once
```

The indented lines belong to the statement above them. A line at column zero ends
the block. Mixing tabs and spaces, or indenting by three spaces and then four,
raises `IndentationError` or `TabError`.

You will meet two related errors:

```text
IndentationError: expected an indented block after 'if' statement on line 3
IndentationError: unindent does not match any outer indentation level
```

The first means the block is empty. The second means the spacing changed without
reason. Both point at a line number, and both are fixed by making the block a
consistent four spaces.

## Part 4: `for` loops

A `for` loop takes one item at a time from a sequence and runs the block for each
item:

```python
total = 0
for n in [1, 2, 3, 4, 5]:
    total = total + n

print(total)        # 15
```

Trace it by hand once:

```text
n = 1  ->  total = 0 + 1  = 1
n = 2  ->  total = 1 + 2  = 3
n = 3  ->  total = 3 + 3  = 6
n = 4  ->  total = 6 + 4  = 10
n = 5  ->  total = 10 + 5 = 15
```

That pattern, start with a value and update it inside the loop, is called an
accumulator. Summing, counting, and finding a maximum all use it.

A loop over a string walks over its characters:

```python
for ch in "EEG":
    print(ch)
# E
# E
# G
```

A loop over a list of channel names walks over the names. There is no need to know
the length in advance:

```python
channels = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
for name in channels:
    print(name)
```

### Filtering into a new list

The most useful loop in data work keeps some items and drops others:

```python
raw_readings = [45, -10, 82, 105, 67]
clean_readings = []

for value in raw_readings:
    if 0 <= value <= 100:
        clean_readings.append(value)

print(clean_readings)       # [45, 82, 67]
```

The original list is unchanged. That is deliberate: you almost never want to
delete items from the list you are looping over, because the indices shift under
you and items get skipped. Build a new list instead.

## Part 5: `range()`

`range()` produces a sequence of integers without storing them all in memory:

```python
for i in range(5):
    print(i)        # 0, 1, 2, 3, 4

for i in range(1, 6):
    print(i)        # 1, 2, 3, 4, 5

for i in range(0, 10, 2):
    print(i)        # 0, 2, 4, 6, 8
```

`range(start, stop)` stops before `stop`, the same rule as slicing in L0.3. If you
want 1 through 15 inclusive, the call is `range(1, 16)`. Writing `range(1, 15)`
gives 14 numbers and a test that fails on the last case.

The loop variable keeps its last value after the loop ends:

```python
for i in range(3):
    pass
print(i)        # 2
```

Do not rely on that. If a value matters after the loop, assign it to a clear name
inside the loop.

## Part 6: `while` loops

A `while` loop repeats as long as its condition stays true:

```python
count = 3
while count > 0:
    print(count)
    count = count - 1
print("Go!")
```

```text
3
2
1
Go!
```

Use `for` when the items or the count are known, and `while` when you stop on a
condition. Halving a number until it reaches 1 is a `while` problem, because the
number of steps is not known in advance:

```python
value = 64
steps = 0

while value > 1:
    value = value // 2
    steps = steps + 1

print(value, steps)     # 1 6
```

The danger is a condition that never becomes false:

```python
count = 3
while count > 0:
    print(count)        # never changes count, runs forever
```

If that happens, press `Ctrl+C` in the terminal. The traceback ends with
`KeyboardInterrupt`. Every `while` loop needs at least one line inside the block
that moves the condition toward false, or a `break`.

`break` leaves the loop immediately:

```python
total = 0
for n in [3, 7, 2, 9]:
    if n > 8:
        break
    total = total + n
print(total)        # 12, the loop stopped before adding 9
```

`continue` skips the rest of the current iteration and moves to the next item. It
is easy to overuse both. A clear `if` that decides what to keep is usually better
than `continue`, and a filter into a new list is usually better than `break`.

## Part 7: `enumerate()` and `zip()`

A loop gives you the item, not the position. When you need both, use `enumerate()`:

```python
channels = ["Fz", "C3", "Cz"]

for index, name in enumerate(channels):
    print(f"Channel {index}: {name}")

# Channel 0: Fz
# Channel 1: C3
# Channel 2: Cz
```

`enumerate()` starts at 0 by default. Pass `start=1` if you want human numbering.

`zip()` walks two lists side by side:

```python
subjects = ["S001", "S002", "S003"]
scores = [0.88, 0.92, 0.79]

for subject, score in zip(subjects, scores):
    print(f"{subject}: {score:.0%}")

# S001: 88%
# S002: 92%
# S003: 79%
```

`zip()` stops at the shorter list. If the two lists should be the same length and
are not, `zip()` will not warn you; it silently drops the extra items. Check
`len()` first when the lengths matter.

The index from `enumerate()` is the standard way to find where something is in a
list:

```python
cz_index = None
for index, name in enumerate(channels):
    if name == "Cz":
        cz_index = index

print(cz_index)     # 2
```

Phase 3 uses this exact pattern to find the column of a channel in an array, after
which the data is indexed by that number rather than by name.

## Part 8: Lecture output, `fizzbuzz_filter.py`

Create `fizzbuzz_filter.py`:

```python
"""FizzBuzz from 1 to 15, then filter a list of sensor readings."""

print("FizzBuzz, 1 to 15")

for n in range(1, 16):
    if n % 3 == 0 and n % 5 == 0:
        print("FizzBuzz")
    elif n % 3 == 0:
        print("Fizz")
    elif n % 5 == 0:
        print("Buzz")
    else:
        print(n)

print()

raw_readings = [45, -10, 82, 105, 67, 0, 99, -3]
clean_readings = []

for value in raw_readings:
    if 0 <= value <= 100:
        clean_readings.append(value)

rejected = len(raw_readings) - len(clean_readings)
print(f"Raw readings:   {raw_readings}")
print(f"Clean readings: {clean_readings}")
print(f"Rejected:       {rejected} of {len(raw_readings)}")
```

Run it:

```bash
python fizzbuzz_filter.py
```

```text
FizzBuzz, 1 to 15
1
2
Fizz
4
Buzz
Fizz
7
8
Fizz
Buzz
11
Fizz
13
14
FizzBuzz

Raw readings:   [45, -10, 82, 105, 67, 0, 99, -3]
Clean readings: [45, 82, 67, 0, 99]
Rejected:       3 of 8
```

### Why the first condition must come first

At `n = 15`, three conditions are true: divisible by 3, divisible by 5, and
divisible by both. The chain takes the first true one. If the order were:

```python
if n % 3 == 0:          # this catches 15 first
    print("Fizz")
elif n % 5 == 0:
    print("Buzz")
elif n % 3 == 0 and n % 5 == 0:     # never reached for 15
    print("FizzBuzz")
```

then 15 would print `Fizz`. Specific conditions go before general ones. The same
ordering rule applies to trial rejection: check the narrow artifact rule before the
broad "amplitude too high" rule, or the broad rule will claim every rejection and
your log will not tell you why.

The filter keeps the boundary values: 0 and 100 are valid, -3 and 105 are not.
Boundary decisions like this should be written down in the code, because "0 to 100
inclusive" and "0 to 100 exclusive" differ by two samples here and by a lot of
trials in a real dataset.

## Part 9: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `SyntaxError: invalid syntax` on an `if` line | Used `=` instead of `==` | Compare with `==` |
| `IndentationError: expected an indented block` | Empty block after `:` | Indent the body four spaces |
| `TabError: inconsistent use of tabs and spaces` | Mixed tabs and spaces | Use spaces only, four per level |
| Loop runs one time too few or too many | `range` stop is exclusive | Use `range(1, n + 1)` for 1 to n |
| `NameError` after a loop | Loop variable not set, or misspelled | Initialise before the loop |
| `while` never ends | Condition never changes | Update the value, or add `break` |
| Items skipped while removing from a list | Mutating the list you loop over | Build a new list with `append` |
| `zip()` silently drops items | Lists have different lengths | Check `len()` first |
| `if x:` is false for `x = 0` | Zero is falsy | Test `if x is not None:` |

## Part 10: Checkpoint

```text
[ ] You can write a four-branch grade chain and say which branch runs for 74
[ ] You can explain why 15 needs the "divisible by both" test first
[ ] You can sum a list with a for loop and with an accumulator
[ ] You know that range(1, 16) gives 1 to 15
[ ] You can write a while loop that halves 64 down to 1 in 6 steps
[ ] You can find the index of "Cz" with enumerate()
[ ] You can pair two lists with zip() and filter by a threshold
[ ] fizzbuzz_filter.py prints the output shown above
[ ] exercises.py prints 6/6 PASS
```

## Part 11: Exercises

The folder contains `exercises.py` with five exercises and six checks:

```bash
python exercises.py
```

Replace every `None` with your answer, and complete the loop blocks marked
`TODO`. The checker prints PASS or FAIL per exercise and continues after a
failure.

1. **Grading.** Set `grade` from `score = 74` with `if` / `elif` / `else`, using
   the cut-offs 80, 65, and 50. The expected grade is `"B"`.
2. **FizzBuzz list.** Loop from 1 to 15 and append the label, or the number
   itself, to `fizzbuzz_results`.
3. **Data filter.** Keep only values from 0 to 100 inclusive in
   `clean_readings`.
4. **`enumerate` and `zip`.** Find the index of `"Cz"` with `enumerate()`, and
   collect subjects with accuracy at least 0.80 using `zip()`.
5. **`while` loop.** Start at `val = 64`, divide by 2 with `//` while `val > 1`,
   and count the steps. The result should be `val = 1` and `steps = 6`.

Two more with no automatic check:

- Change the FizzBuzz range to `range(1, 31)` and check 15, 30, and 21 by hand.
- Rewrite the reading filter with `continue` instead of an `if`, then decide which
  version you would rather debug at 2 a.m.

## Part 12: What comes next

L0.5 wraps the loop body in a function, adds parameters and defaults, and splits
reusable code into its own file. `filter_valid` in that lecture is the same filter
you just wrote, with the limits as parameters instead of constants. The Phase 0
project then calls those functions over ten subjects and three sessions.

Keep `fizzbuzz_filter.py`. It is a fast check that a new environment runs loops
and conditions correctly.
