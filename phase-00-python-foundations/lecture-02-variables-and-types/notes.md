# L0.2: Variables, Types and Operators

**Phase 0: Python Foundations** | Roadmap ID: `L0.2` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** Variables as labels, `int` / `float` / `str` / `bool` / `None`, arithmetic and comparison operators, f-strings
**Expected output:** a working `bmi_calculator.py` and five solved exercises in `exercises.py`

## What this lecture is

The first lecture that is actually about Python code. Four things: values, the
names you give them, the operations you perform on them, and the text you print.
The output is a BMI calculator that reads two numbers from the keyboard and prints
a formatted result.

**Requires:** [L0.1](../lecture-01-setup-and-first-program/notes.md) and a working
`.venv`.

## Why we do it now

Every program in this course is built from these four things, including the EEGNet
training loop in Phase 5. Two habits are formed here, and both turn into real bugs
later if they are skipped:

1. **`=` assigns, `==` compares.** In Phase 2 you will write `y = labels` and
   `if accuracy == 1.0:` in the same file.
2. **A variable is a name pointing at an object, not a box holding a copy.** When
   you write `b = a`, both names point at the same object. In Phase 1, slicing an
   array returns a view of the same memory, and editing it silently changes the
   original.

## What you can do after this lecture

- Read a simple Python expression and predict its value and its type.
- Explain why `7 / 2`, `7 // 2` and `7 % 2` give different answers.
- Format numbers in output with f-strings, including decimals and percentages.
- Write a script that reads input, converts it, computes, and prints.
- Spot a type error before running the file.

## Where it leads

L0.3 puts many values into lists, tuples and dictionaries, and the output becomes
an EEG metadata structure: subjects, sessions, channels, trial counts. That is the
shape of the data MNE gives you in Phase 3:
[L0.3 Lists, tuples and dictionaries](../lecture-03-lists-tuples-dicts/notes.md).

---

## Part 1: What a computer actually does

A computer has three parts that matter for programming:

1. **Memory:** a long row of numbered slots that hold values.
2. **An arithmetic unit:** addition, subtraction, comparison.
3. **Control flow:** the ability to choose which instruction runs next.

Python is notation for instructing those three things. The machine does not
understand your intention; it executes a sequence of operations very quickly. A
program that produces the wrong number is not lying to you. It did exactly what
you wrote.

Most of this lecture is about the gap between what you meant and what you wrote.

---

## Part 2: Variables are labels

```python
x = 5
```

When Python executes that line:

1. It creates an object holding `5`.
2. It binds the name `x` to that object.

```text
x ---> [ 5 ]
```

`x` is not `5`. `x` is a name that refers to the object `5`. The distinction
sounds academic until you see it:

```python
a = 10
b = a          # b and a now refer to the same object
a = a + 5      # a is rebound to a new object, 15
print(a)       # 15
print(b)       # 10
```

`b` did not change, because `b` was never a copy of `a`. It is a second label.
Rebinding `a` points `a` somewhere else and leaves `b` alone.

This matters more than it looks. In Phase 1:

```python
view = eeg[:, :10]   # same memory, not a copy
view[:] = 0          # this modifies eeg as well
```

The same label-versus-object question, with much more expensive consequences.

### `=` is assignment, not equality

In mathematics, `x = 5` states a fact. In Python it is an action: bind the name
on the left to the value on the right.

That is why this is valid:

```python
x = 5
x = x + 1     # evaluate the right side (6), then bind x to it
print(x)      # 6
```

Python always evaluates the **right side first**. `x + 1` reads the current
object, produces a new one, and only then is `x` rebound.

### Naming rules

| Rule | Valid | Invalid |
| :--- | :--- | :--- |
| Letters, digits, underscore only | `trial_count` | `trial-count` (parsed as subtraction) |
| Cannot start with a digit | `ch2` | `2ch` |
| Case sensitive | `Bmi` and `bmi` differ | n/a |
| Cannot be a keyword | `total` | `class`, `for`, `None` |

Convention: `snake_case` for variables and functions, `UPPER_CASE` for constants
that you do not intend to change. Consistency is worth more than cleverness.

### Augmented assignment

```python
total = 0
total += 5     # same as total = total + 5
total *= 2     # 10
```

`+=`, `-=`, `*=`, `/=` exist for convenience. There is no `++` in Python.

---

## Part 3: Data types

Every object has a type. The type decides which operations are legal and what
they return.

| Value | Type | Meaning |
| :--- | :--- | :--- |
| `5` | `int` | Whole number, arbitrary precision |
| `5.0` | `float` | Floating-point number (64-bit by default) |
| `"Zebra"` | `str` | Text, in quotes |
| `True` / `False` | `bool` | Logical value |
| `None` | `NoneType` | Deliberate absence of a value |

```python
age = 20              # int
height_m = 1.75       # float
name = "Zebra"        # str
is_student = True     # bool
middle_name = None    # NoneType
```

### Checking a type

```python
print(type(5))        # <class 'int'>
print(type(5.0))      # <class 'float'>
print(type("Zebra"))  # <class 'str'>
print(type(True))     # <class 'bool'>
print(type(None))     # <class 'NoneType'>
```

`type(x)` returns the type object; `type(x).__name__` returns just the name as a
string, which is what you want when printing a report.

### int and float are not interchangeable

```python
4 / 2        # 2.0  - division always returns float
4 // 2       # 2    - floor division returns int
int(5.9)     # 5    - truncates toward zero, does not round
round(5.9)   # 6    - rounds
1 + 1.0      # 2.0  - int promoted to float, silently
```

That last line is the one to remember. Python will not stop you from mixing
`int` and `float`; it promotes the result to `float`. In a report that expects an
integer count, `2.0` and `2` print differently, and downstream code may compare
them differently.

Floats are binary fractions and cannot represent every decimal exactly:

```python
0.1 + 0.2          # 0.30000000000000004
0.1 + 0.2 == 0.3   # False
```

This is not a Python bug; it is how IEEE-754 works. It is also why Phase 2 uses
tolerances when comparing scores, and why you should never test a metric for
exact equality.

### Strings

```python
first = "motor"
second = "imagery"
print(first + " " + second)   # motor imagery
print("ab" * 3)               # ababab
print(len("Zebra"))           # 5
print("BCI"[0])               # B
```

`+` concatenates, `*` repeats, `len()` counts characters. Strings are covered in
depth in L0.3, together with indexing.

### Booleans, and a detail that surprises people

`True` and `False` are the results of comparisons. They are also numbers:
`bool` is a subclass of `int`.

```python
True + True     # 2
True * 10       # 10
```

This is rarely useful, but it explains output you will see in Phase 2, when
`sum(y == 1)` counts the positive labels.

### None

`None` means "no value", and it is not the same as `0`, `""`, or `False`.

```python
result = None
print(result is None)   # True
```

Use `is None` for the check, not `== None`. `None` is a single shared object, so
identity is the correct question.

### Does Python coerce types silently?

Mostly no, and that is good news. `"3" + 3` raises `TypeError` immediately rather
than producing `"33"` or `6`. The silent conversions that do happen are numeric
promotion (`int` to `float`), `bool` to `int`, and explicit conversions you asked
for (`int("5")`, `float("1.75")`).

So when a value looks wrong but no error was raised, look for:

- an explicit conversion you wrote, such as `int(5.9)`,
- a division that returned a float where you expected an int,
- a comparison between `int` and `float`.

---

## Part 4: Operators

### Arithmetic

| Operator | Meaning | Example | Result | Type |
| :--- | :--- | :--- | :--- | :--- |
| `+` | Addition | `5 + 2` | `7` | `int` |
| `-` | Subtraction | `5 - 2` | `3` | `int` |
| `*` | Multiplication | `5 * 2` | `10` | `int` |
| `**` | Power | `2 ** 3` | `8` | `int` |
| `/` | True division | `7 / 2` | `3.5` | `float` |
| `//` | Floor division | `7 // 2` | `3` | `int` |
| `%` | Remainder | `7 % 2` | `1` | `int` |

### The division trap

```python
7 / 2      # 3.5   - always float, even when it divides evenly: 4 / 2 -> 2.0
7 // 2     # 3     - floor division
7 % 2      # 1     - remainder
```

Floor division rounds **down**, not toward zero:

```python
-7 // 2    # -4
-7 % 2     # 1
```

Use `//` when you need a whole number of groups, and `%` when you need what is
left over, or to test divisibility: `n % 2 == 0` is the standard even-number
test.

### Division by zero

```python
10 / 0     # ZeroDivisionError: division by zero
10 // 0    # ZeroDivisionError: integer division or modulo by zero
```

This is a runtime error, not a syntax error, so it appears only when that line
executes. In the BMI script it is why a height of `0` crashes the program.

### Comparison

```python
5 == 5     # True    equal
5 != 3     # True    not equal
7 > 3      # True
7 < 3      # False
7 >= 7     # True
7 <= 6     # False
```

Comparison returns a `bool`, which is what makes `if` statements work in L0.4.

Python allows chained comparisons, which read exactly like mathematics:

```python
18.5 <= bmi <= 24.9     # equivalent to (18.5 <= bmi) and (bmi <= 24.9)
```

### `=` versus `==`

| Symbol | Meaning | Example | Result |
| :--- | :--- | :--- | :--- |
| `=` | Assignment | `x = 5` | `x` now refers to `5` |
| `==` | Equality test | `x == 5` | `True` or `False` |

A single `=` inside a comparison does not raise a friendly error. In L0.4, where
conditions are introduced, `if x = 5:` is a `SyntaxError`, but in some other
positions it silently assigns and the program continues with the wrong value.
Write `==` whenever you mean "is equal".

### Precedence

`2 + 3 * 4` is `14`, not `20`. Multiplication binds tighter than addition; `**`
binds tighter than both. When in doubt, use parentheses. They cost nothing and
remove the doubt.

---

## Part 5: f-strings

An f-string is a string literal prefixed with `f`. Anything inside `{}` is
evaluated and inserted:

```python
name = "Zebra"
age = 20
gpa = 3.678

print(f"Name: {name}, Age: {age}, GPA: {gpa:.2f}")
# Name: Zebra, Age: 20, GPA: 3.68
```

Formatting options, after a colon:

| Spec | Meaning | Example |
| :--- | :--- | :--- |
| `:.2f` | Fixed point, 2 decimals | `3.678` -> `3.68` |
| `:.1%` | Percent, 1 decimal | `0.856` -> `85.6%` |
| `:,` | Thousands separator | `1234567` -> `1,234,567` |
| `:>8` | Right-align in 8 characters | `42` -> `      42` |

The `%` spec multiplies by 100 for you: `f"{0.856:.1%}"` prints `85.6%`, not
`0.9%`. This is useful in Phase 2, where accuracies are naturally decimals.

Common mistakes:

```python
print("BMI: {bmi:.2f}")     # missing f - prints the braces literally
print(f"BMI: {bmi.2f}")     # missing colon - SyntaxError: invalid decimal literal
print(f"BMI: {bmi:.2f")     # unclosed brace - SyntaxError
```

If a formatted string prints `{bmi}` instead of a number, the `f` is missing.

---

## Part 6: Lecture output: the BMI calculator

Create `bmi_calculator.py`:

```python
weight_kg = float(input("Enter your weight in kg: "))
height_m = float(input("Enter your height in meters: "))

bmi = weight_kg / (height_m ** 2)
is_healthy_range = 18.5 <= bmi <= 24.9

print(f"Weight: {weight_kg:.1f} kg")
print(f"Height: {height_m:.2f} m")
print(f"BMI:    {bmi:.2f}")
print(f"Healthy range (18.5 - 24.9): {is_healthy_range}")
```

Run it:

```bash
python bmi_calculator.py
```

```text
Enter your weight in kg: 70
Enter your height in meters: 1.75
Weight: 70.0 kg
Height: 1.75 m
BMI:    22.86
Healthy range (18.5 - 24.9): True
```

### Line by line

- `input("...")` prints the prompt and reads one line from the keyboard. **It
  always returns a string**, even when you type digits.
- `float(...)` converts that string to a number. Without it, `weight_kg / ...`
  would raise `TypeError: unsupported operand type(s) for /: 'str' and 'float'`.
- `height_m ** 2` squares the height. Parentheses around the denominator are
  mandatory: `weight / height ** 2` also works because `**` binds tighter than
  `/`, but writing `weight / (height ** 2)` removes any doubt.
- `18.5 <= bmi <= 24.9` produces a `bool` that is printed as `True` or `False`.

### What happens when the input is not a number

```text
Enter your weight in kg: seventy
ValueError: could not convert string to float: 'seventy'
```

A `ValueError`, raised on the `float(...)` line. This is the first error in the
course that depends on user input rather than on your code. Handling it properly
needs `try`/`except`, which arrives after L0.4. For now, read the traceback and
type a number.

### Units

The formula assumes kilograms and metres. With pounds or centimetres the number
is still computed and still printed, and it is meaningless. This is the same
failure that appears in Phase 3 when EEG data is in microvolts but the filter
assumes volts: no error, wrong answer.

---

## Part 7: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `TypeError: unsupported operand type(s) for /: 'str' and 'float'` | Forgot `float(input(...))` | Convert at the boundary |
| `NameError: name 'bmi' is not defined` | Used before assignment, or typo | Assign first; check spelling |
| `ValueError: could not convert string to float` | Non-numeric input | Type digits; `try`/`except` later |
| `ZeroDivisionError` | Height entered as `0` | Guard the input |
| Prints `BMI: {bmi:.2f}` | Missing `f` prefix | Add `f` before the quote |
| `SyntaxError` on `x == 5` used alone | Comparison is not a statement in this position | Assign the result: `is_five = x == 5` |
| `x = 5 = 6` | Chained assignment misuse | One `=` per name |
| Result is `2.0` where `2` expected | `/` returns float | Use `//` or `int(...)` |
| BMI slightly off from a calculator | Float rounding, or unit mismatch | Compare with tolerance; check units |

---

## Part 8: Checkpoint

```text
[ ] You can explain why b stays 10 after a = a + 5
[ ] You can name the type of 5, 5.0, "5", True and None
[ ] You know which of /, //, % returns a float
[ ] You can predict 7 // 2, -7 // 2, 7 % 2 and -7 % 2
[ ] You can write an f-string with two decimals and one with a percent
[ ] bmi_calculator.py runs and prints 22.86 for 70 kg and 1.75 m
[ ] exercises.py prints 5/5 PASS
```

---

## Part 9: Exercises

The folder contains `exercises.py` with five exercises and a checker:

```bash
python exercises.py
```

Replace each `None` with your answer. The checker prints PASS or FAIL per
exercise, with the expected value, and does not stop at the first mistake.

1. **Assignment trace.** Predict `b` after `a = 10; b = a; a = a + 5` *before*
   running anything. Then verify. Explain in one sentence why `b` did not change.
2. **Floor division and remainder.** Split 29 students into groups of 4. Compute
   `full_groups` with `//` and `leftover` with `%`. Both must be `int`.
3. **Temperature conversion.** Convert `celsius = 37.0` to Fahrenheit with
   `(celsius * 9 / 5) + 32`, and build `temp_text` as `"37.0 C = 98.6 F"`.
4. **Even check.** Set `is_even` for `number = 42` using `%` and `==`.
5. **BMI.** Compute `bmi` and `is_healthy_range` for 70 kg and 1.75 m.

Two more with no automatic check:

- Change the BMI inputs to pounds and inches, run it, and observe that the program
  still reports a number. Write down why a plausible-looking output is not
  evidence that the code is correct.
- Print the type of every intermediate value in the BMI script using
  `type(...).__name__`. Confirm that `weight_kg` is a `float` after conversion and
  a `str` before it.

---

## Part 10: What comes next

L0.3 introduces the three containers that hold many values at once: lists,
tuples, and dictionaries. The output is an EEG metadata structure (subjects,
sessions, channel names, trial counts), which is the shape of data you will load
from MNE in Phase 3:
[L0.3 Lists, tuples and dictionaries](../lecture-03-lists-tuples-dicts/notes.md).

Keep `bmi_calculator.py`. In L0.4 you will add branching to it so that it prints a
category instead of a bare boolean, and in L0.5 you will move the calculation into
a function.
