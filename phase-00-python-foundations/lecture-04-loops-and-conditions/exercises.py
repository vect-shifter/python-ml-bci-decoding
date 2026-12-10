"""Exercises for Lecture L0.4: loops and conditions.

Run:

    python exercises.py

Replace every `None` with your answer, and replace the `TODO` blocks with loops.
Do not edit anything below the "self-check" line. The checker prints PASS or FAIL
for each check and keeps going, so you can see all six results in one run.
"""

# ---------------------------------------------------------------- Exercise 1
# Grade the score with if / elif / else:
#   >= 80 -> "A"
#   >= 65 -> "B"
#   >= 50 -> "C"
#   below 50 -> "F"
score = 74
grade = None  # TODO: write the if / elif / else chain here


# ---------------------------------------------------------------- Exercise 2
# FizzBuzz from 1 to 15 inclusive. Append to fizzbuzz_results:
#   "FizzBuzz" when divisible by 3 and by 5
#   "Fizz"     when divisible by 3
#   "Buzz"     when divisible by 5
#   the integer itself otherwise
fizzbuzz_results = []
# TODO: loop with range(1, 16) and append the right value


# ---------------------------------------------------------------- Exercise 3
# Keep only readings from 0 to 100 inclusive. Do not change raw_readings.
raw_readings = [45, -10, 82, 105, 67, 0, 99, -3]
clean_readings = []
# TODO: loop over raw_readings and append the valid values


# ---------------------------------------------------------------- Exercise 4
# Part A: find the index of "Cz" with enumerate().
channels = ["Fz", "C3", "Cz", "C4", "Pz"]
cz_index = None  # TODO: loop with enumerate(channels)

# Part B: keep subject IDs with accuracy at least 0.80, using zip().
subjects = ["S001", "S002", "S003", "S004"]
accuracies = [0.85, 0.72, 0.91, 0.79]
passing_subjects = []
# TODO: loop with zip(subjects, accuracies) and append the passing IDs


# ---------------------------------------------------------------- Exercise 5
# Halve val with // while it is greater than 1, and count the steps.
# Starting at 64, the loop should end with val = 1 and steps = 6.
val = 64
steps = 0
# TODO: write the while loop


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
        "1 grade for score 74",
        grade == "B",
        f'expected "B" from the 80 / 65 / 50 cut-offs, got {grade!r}',
    )
    check(
        "2 fizzbuzz_results",
        fizzbuzz_results
        == [
            1, 2, "Fizz", 4, "Buzz", "Fizz", 7, 8, "Fizz", "Buzz",
            11, "Fizz", 13, 14, "FizzBuzz",
        ],
        f"expected 15 values from range(1, 16), got {fizzbuzz_results!r}",
    )
    check(
        "3 clean_readings",
        clean_readings == [45, 82, 67, 0, 99] and raw_readings == [45, -10, 82, 105, 67, 0, 99, -3],
        f"expected [45, 82, 67, 0, 99] and an unchanged raw list, got {clean_readings!r}",
    )
    check(
        "4a cz_index",
        cz_index == 2,
        f"expected index 2 from enumerate(), got {cz_index!r}",
    )
    check(
        "4b passing_subjects",
        passing_subjects == ["S001", "S003"],
        f"expected ['S001', 'S003'] for accuracy at least 0.80, got {passing_subjects!r}",
    )
    check(
        "5 while loop",
        val == 1 and steps == 6,
        f"expected val = 1 and steps = 6 from 64, got val = {val!r} and steps = {steps!r}",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("L0.4 complete. Move on to L0.5.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
