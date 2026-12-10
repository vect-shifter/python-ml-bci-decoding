# L0.5: Functions and Modules

**Phase 0: Python Foundations** | Roadmap ID: `L0.5` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** `def`, parameters and arguments, default values, `return` versus `print`, scope, imports, writing your own module, `if __name__ == "__main__"`
**Expected output:** a reusable `utils.py`, a `main.py` that imports it, and eight solved checks in `exercises.py`
**Requires:** [L0.4 Loops and conditions](../lecture-04-loops-and-conditions/notes.md). You need `for`, `if`, and list filtering.
**Next:** [Phase 0 project, EEG Trial Organizer](../project-eeg-trial-organizer/README.md)

## What this lecture is

A lecture about naming a block of code so that you can run it again without
copying it. That is a function. It takes inputs, does work, and sends a result
back. The second half is about files: a `.py` file full of functions is a module,
and another file can import it. The output is a small `utils.py` with a mean and a
filter, plus a `main.py` that uses both.

## Why we do it now

The filter you wrote in L0.4 works for one list with fixed limits. Phase 3 needs
the same filter for every subject, every session, and every channel, with limits
that change per dataset. Copying the loop into each place means fixing every copy
when the rule changes, and one copy always gets missed.

Functions also make a bug findable. A function with a name can be tested alone:
call it with `[288, 280, 286]` and check the answer. Code inside a 200-line script
cannot be tested without running the whole script.

Modules are how Python itself is organised. `math`, `numpy`, and `mne` are modules
of functions. After this lecture, your own code has the same shape.

## What you can do after this lecture

- Write a function with parameters and a return value, and call it correctly.
- Explain the difference between `print` and `return`, and predict what a function
  without `return` gives you.
- Use a default parameter, and explain why a mutable default is a trap.
- Read a `NameError` or `UnboundLocalError` and say which scope caused it.
- Split code into a module and import it from another file.
- Use `if __name__ == "__main__":` to separate a demo from a library.

## Where it leads

The Phase 0 project is four functions over a dictionary of ten subjects. Phase 2
uses `make_pipeline` and custom scorer functions. Phase 3 wraps preprocessing in
one function so that the same steps are applied identically to training and test
data, which is the whole defence against leakage. All of it is this lecture,
repeated at a larger scale.

---

## Part 1: Duplication is the problem

Suppose you need to double three numbers:

```python
a = 5 * 2
b = 7 * 2
c = 9 * 2
```

That is fine. Now suppose the rule changes to "double, then add one". You edit
three places, and the fourth place you forget is the bug. A function gives the
rule one name and one body:

```python
def double(x):
    return x * 2

print(double(5))    # 10
print(double(7))    # 14
```

Read the definition line by line:

```text
def        start a definition
double     the name you will call
(x)        one parameter, called x inside the body
:          the body follows, indented four spaces
return     send this value back to the caller
```

The body runs when you call the function, not when you define it. `double(5)` is
the call: Python binds `x = 5`, runs the body, and returns `10`.

A definition must be executed before the call:

```python
print(double(5))    # NameError: name 'double' is not defined

def double(x):
    return x * 2
```

In a script, put definitions above the code that calls them. That ordering rule
explains a `NameError` that beginners often read as "the function does not exist".
It exists, but the `def` line had not run yet.

## Part 2: Parameters and arguments

A parameter is the name in the definition. An argument is the value you pass:

```python
def scale(x, factor):
    return x * factor

scale(5, 3)         # 15
scale(3, 5)         # 15, but the meaning is different
```

Position matters when you pass values without names. Keyword arguments remove the
ambiguity:

```python
scale(x=5, factor=3)        # 15
scale(factor=3, x=5)        # 15
```

Mixing is allowed if positional arguments come first:

```python
scale(5, factor=3)          # 15
scale(x=5, 3)               # SyntaxError
```

A default value makes a parameter optional:

```python
def add(a, b=10):
    return a + b

add(5)          # 15, b uses 10
add(5, 3)       # 8, b is 3
```

Default values are evaluated once, when the function is defined. That is harmless
for numbers and strings and dangerous for lists and dicts:

```python
def add_channel(name, channels=[]):
    channels.append(name)
    return channels

print(add_channel("Fz"))    # ['Fz']
print(add_channel("Cz"))    # ['Fz', 'Cz']  the same list was reused
```

The second call sees the list from the first call. Fix it with `None` and create
the list inside the body:

```python
def add_channel(name, channels=None):
    if channels is None:
        channels = []
    channels.append(name)
    return channels
```

The same trap exists in scikit-learn and in your own Phase 3 preprocessing code.
`None` as a default is the standard fix.

### Keyword-only arguments

A `*` in the signature makes the rest keyword-only:

```python
def filter_valid(values, *, low=0, high=100):
    ...

filter_valid(raw, 20, 80)       # TypeError
filter_valid(raw, low=20, high=80)   # correct
```

This is useful when two parameters are both numbers and swapping them would be a
silent bug. You will see the pattern in library functions, but plain defaults are
enough for this course.

## Part 3: `return` versus `print`

This is the distinction that causes the most confusion in Phase 0:

```python
def print_double(x):
    print(x * 2)        # displays, sends nothing back

y = print_double(5)     # prints 10 on screen
print(y)                # None
```

`print` writes text to the terminal. `return` sends a value back to the code that
called the function, where it can be stored, compared, or passed on.

```python
def return_double(x):
    return x * 2

y = return_double(5)
print(y)                # 10
print(y + 1)            # 11
```

A function with no `return` statement, or a bare `return`, sends `None` back. That
is why `y` above is `None`, not `10`. The printed 10 is gone; only the human saw
it.

A useful test: if you cannot assign the result to a variable and use it, the
function should probably be returning instead of printing. Printing belongs at the
edge of the program, in `main()`, where a human is reading.

A function can return several values, packed into a tuple:

```python
def min_max(values):
    return min(values), max(values)

low, high = min_max([3, 1, 8])
print(low, high)        # 1 8
```

`min_max` returns a tuple `(1, 8)`, and `low, high = ...` unpacks it. The Phase 0
project returns `(subject_id, average)` from `find_best_subject` this way.

`return` also stops the function immediately. A guard clause at the top keeps the
main body unindented:

```python
def compute_mean(values):
    if not values:
        return None
    return sum(values) / len(values)
```

Be careful about returning `None` as an error signal. A caller who forgets to
check will get `TypeError: unsupported operand type(s)` on the next line. Raising
`ValueError` is clearer, and both are covered when errors are handled properly. In
the exercises, the input is never empty, so the simple version is fine.

## Part 4: Scope

Variables created inside a function are local. They exist only while the function
runs:

```python
def compute_square(n):
    result = n * n
    return result

print(compute_square(4))    # 16
print(result)               # NameError: name 'result' is not defined
```

A function can read a global variable, but assigning to a name inside the function
creates a local one:

```python
rate = 250

def show_rate():
    print(rate)             # 250, reading the global

def change_rate():
    rate = 500              # this is a new local name, global unchanged

change_rate()
print(rate)                 # 250
```

Python decides scope by where a name is assigned, not by the order of lines. That
produces `UnboundLocalError`, which looks strange the first time:

```python
count = 0

def increment():
    count = count + 1       # UnboundLocalError

increment()
```

`count = ...` makes `count` local for the whole function, so the right-hand side
reads a local name that has no value yet. The `global` keyword would fix this, and
you should almost never use it. Pass the value in and return the new value:

```python
def increment(count):
    return count + 1

count = increment(count)
```

The same rule applies to mutable globals: editing a list from inside a function
works without `global`, because you are mutating an object, not rebinding a name.
That is convenient and easy to abuse. Pass the list as a parameter, and return a
new list when the caller should keep the original.

## Part 5: Modules

A module is a `.py` file containing definitions. `utils.py` is a module named
`utils`.

### Standard library and installed packages

```python
import math
print(math.sqrt(16))        # 4.0

from math import pi, sqrt
print(round(pi, 4))         # 3.1416
print(sqrt(81))             # 9.0

import numpy as np          # alias, the convention everywhere in this course
print(np.__version__)
```

`import math` loads the module and gives you `math.name`. `from math import pi`
copies one name into your file. Aliases keep long names short: `numpy as np`,
`pandas as pd`, `matplotlib.pyplot as plt`. Those three aliases are used in
almost every Python file you will read.

Imports go at the top of the file. Python style is standard library first, then
third-party packages, then your own modules, separated by blank lines.

### Your own module

Create `utils.py` and `main.py` in the same folder. `main.py` uses
`from utils import ...`, and Python looks for `utils.py` in the folder of the
script being run. That is why you run `python main.py` from inside the lecture
folder, not from the repository root. If the import fails, the message is:

```text
ModuleNotFoundError: No module named 'utils'
```

That error means the file was not found on the import path, not that the functions
are missing. Check the working directory, the filename, and the spelling.

### `if __name__ == "__main__":`

Every module has a name. When you run a file directly, its name is `"__main__"`.
When another file imports it, its name is the module name, `"utils"`. This block
runs only in the first case:

```python
if __name__ == "__main__":
    print("this is a demo, not part of the library")
```

Put demo code, test prints, and command-line behaviour there. Put reusable
functions above it. Importing the module then gives you the functions without
printing anything, which is what a library should do.

### Naming a file after a standard library module

If you create `random.py` or `math.py` in your folder, `import random` may load
your file instead of the standard library, and the error will be confusing. Do not
name your files after modules you import. `utils.py` is safe.

## Part 6: Lecture output, `utils.py` and `main.py`

`utils.py`:

```python
"""Small reusable helpers for Phase 0."""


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
```

Run the demo:

```bash
python utils.py
```

```text
Raw:     [10, 20, 30, -5, 120]
Cleaned: [10, 20, 30]
Mean:    20.00
Trials:  3 sessions, mean 284.67, min 280, max 288
```

`main.py`:

```python
"""Use the helpers from utils.py in a second file."""

from utils import compute_mean, describe_trials, filter_valid

scores = [72, 85, -1, 91, 105, 88]
valid_scores = filter_valid(scores)

print(f"Valid scores: {valid_scores}")
print(f"Average:      {compute_mean(valid_scores):.2f}")

trials = [288, 280, 286]
print(f"Session log:  {describe_trials(trials)}")
print(f"Raw scores:   {scores}")
```

```bash
python main.py
```

```text
Valid scores: [72, 85, 91, 88]
Average:      84.00
Session log:  3 sessions, mean 284.67, min 280, max 288
Raw scores:   [72, 85, -1, 91, 105, 88]
```

Notice three things:

1. `main.py` did not print the demo from `utils.py`, because the `__main__` block
   did not run on import.
2. `filter_valid` returned a new list, so `scores` is unchanged at the bottom.
3. `describe_trials` calls `compute_mean` inside the module. One function can use
   another; that is how a module grows.

## Part 7: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `NameError: name 'double' is not defined` | Called before `def` ran, or typo | Define above the call |
| `TypeError: double() missing 1 required positional argument` | Wrong number of arguments | Pass every required parameter |
| `TypeError: double() got an unexpected keyword argument` | Misspelled parameter name | Match the signature |
| `AttributeError: 'NoneType' object has no attribute ...` | Function printed instead of returned | Use `return` |
| A function prints the right value, caller gets `None` | No `return` | Return the value |
| `UnboundLocalError` | Assigned to a global name inside the function | Pass it in, return it out |
| `ModuleNotFoundError: No module named 'utils'` | Wrong working directory or filename | Run from the file's folder; check spelling |
| `ImportError: cannot import name 'filter_valid'` | Name misspelled or not defined | Check the module's function names |
| Imported module runs its demo every time | Demo not inside `__main__` block | Guard it |
| Default list keeps old values | Mutable default evaluated once | Use `None` and create inside |

## Part 8: Checkpoint

```text
[ ] You can write double(x) that returns, not prints
[ ] You can explain why add_channel("Cz") sees the list from the first call
[ ] You know what a function returns when it has no return statement
[ ] You can name the four parts of a function definition line
[ ] You can explain why result is a NameError outside compute_square
[ ] You can import math and use one function from it
[ ] utils.py prints its demo, and main.py prints only its own output
[ ] exercises.py prints 8/8 PASS
```

## Part 9: Exercises

The folder contains `exercises.py` with five functions to complete and eight
checks:

```bash
python exercises.py
```

Replace each `pass` with the body. The checker prints PASS or FAIL per check and
continues after a failure.

1. **Return, not print.** `double(x)` returns `x * 2`.
2. **Default parameter.** `scale_value(x, factor=2)` returns `x * factor`, using
   the default when `factor` is omitted.
3. **Mean.** `compute_mean(values)` returns the average of a list.
4. **Filter.** `filter_valid(values, low=0, high=100)` returns a new list with the
   values inside the limits, and leaves the input untouched.
5. **Standard library.** `hypotenuse(a, b)` returns `math.sqrt(a ** 2 + b ** 2)`.

The sixth task has no automatic check:

- Copy `compute_mean` and `filter_valid` into `utils.py`, then import them from a
  second file. Run the second file and confirm it prints the imported results.

## Part 10: What comes next

The Phase 0 project puts all five lectures together. You get a dictionary of ten
subjects with three session counts each, and you implement four functions:
`compute_average`, `compute_all_averages`, `find_best_subject`, and
`get_subject_report`. The grader checks the function results, that the input
dictionary did not change, and that printing happens only in `main()`.

Start with the project README, then run the checker as you go:

```bash
python check_project.py
```
