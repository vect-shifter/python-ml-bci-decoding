"""Exercises for Lecture L0.2: variables, types and operators.

Run:

    python exercises.py

Replace every `None` with your answer. Do not edit anything below the
"self-check" line. The checker prints PASS or FAIL for each exercise and keeps
going, so you can see all five results in one run.
"""

# ---------------------------------------------------------------- Exercise 1
# Assignment trace. Predict the value of `b` BEFORE running the file.
a = 10
b = a
a = a + 5

predicted_b = None  # TODO: what does b refer to after line 3?


# ---------------------------------------------------------------- Exercise 2
# 29 students, groups of 4. How many complete groups, and how many left over?
total_students = 29
group_size = 4

full_groups = None  # TODO: use // ; must be an int
leftover = None     # TODO: use %  ; must be an int


# ---------------------------------------------------------------- Exercise 3
# Convert 37.0 C to Fahrenheit, then format it as "37.0 C = 98.6 F".
celsius = 37.0

fahrenheit = None  # TODO: (celsius * 9 / 5) + 32
temp_text = None   # TODO: f-string, one decimal place on both numbers


# ---------------------------------------------------------------- Exercise 4
# True if `number` is even, False otherwise.
number = 42

is_even = None  # TODO: use % and ==


# ---------------------------------------------------------------- Exercise 5
# BMI for 70 kg and 1.75 m, plus the healthy-range boolean.
weight_kg = 70.0
height_m = 1.75

bmi = None               # TODO: weight_kg / (height_m ** 2)
is_healthy_range = None  # TODO: 18.5 <= bmi <= 24.9


# ------------------------------------------------------------- self-check
def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    check(
        "1 assignment trace",
        predicted_b == 10,
        f"b is a second label, not a copy; expected 10, got {predicted_b!r}",
    )
    check(
        "2a full_groups",
        type(full_groups) is int and full_groups == 7,
        f"expected int 7 from 29 // 4, got {full_groups!r} ({type(full_groups).__name__})",
    )
    check(
        "2b leftover",
        type(leftover) is int and leftover == 1,
        f"expected int 1 from 29 % 4, got {leftover!r} ({type(leftover).__name__})",
    )
    check(
        "3a fahrenheit",
        isinstance(fahrenheit, float) and abs(fahrenheit - 98.6) < 1e-9,
        f"expected 98.6, got {fahrenheit!r}",
    )
    check(
        "3b temp_text",
        temp_text == "37.0 C = 98.6 F",
        f'expected "37.0 C = 98.6 F", got {temp_text!r}',
    )
    check(
        "4 is_even",
        is_even is True,
        f"expected True (42 % 2 == 0), got {is_even!r}",
    )
    check(
        "5a bmi",
        isinstance(bmi, float) and abs(bmi - 22.857142857142858) < 1e-9,
        f"expected about 22.86, got {bmi!r}",
    )
    check(
        "5b is_healthy_range",
        is_healthy_range is True,
        f"expected True, got {is_healthy_range!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L0.2 complete. Move on to L0.3.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
