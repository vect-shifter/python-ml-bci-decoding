"""Grade the Phase 0 project: EEG trial organizer.

Run from this folder:

    python check_project.py

The checker imports eeg_trial_organizer.py, calls the four required functions,
and prints PASS or FAIL for each criterion in the README. It does not stop at the
first failure, so one run shows everything that still needs work.
"""

import contextlib
import copy
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    import eeg_trial_organizer as project
except Exception as exc:
    print("Could not import eeg_trial_organizer.py")
    print(f"{type(exc).__name__}: {exc}")
    print("Fix the error above, then run the checker again.")
    raise SystemExit(1)


EXPECTED_DATA = {
    "S001": [288, 280, 286],
    "S002": [270, 275, 268],
    "S003": [288, 288, 284],
    "S004": [260, 255, 265],
    "S005": [282, 279, 285],
    "S006": [250, 262, 258],
    "S007": [288, 286, 288],
    "S008": [274, 270, 276],
    "S009": [266, 269, 272],
    "S010": [280, 284, 278],
}
EXPECTED_AVERAGES = {
    subject_id: sum(sessions) / len(sessions)
    for subject_id, sessions in EXPECTED_DATA.items()
}
BEST_SUBJECT = "S007"
MISSING_MESSAGE = "Subject S099 not found."


def safe_call(fn, *args):
    """Return (True, result) or (False, error message)."""
    if fn is None:
        return False, "function not found in eeg_trial_organizer.py"
    try:
        return True, fn(*args)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def silent_call(fn, *args):
    """Call a function and capture anything it prints."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        ok, value = safe_call(fn, *args)
    return ok, value, buffer.getvalue()


def run_checks():
    results = []

    def check(name, passed, hint):
        results.append(passed)
        if passed:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}  ->  {hint}")

    data = getattr(project, "subjects_data", None)
    snapshot = copy.deepcopy(data) if isinstance(data, dict) else None

    compute_average = getattr(project, "compute_average", None)
    compute_all_averages = getattr(project, "compute_all_averages", None)
    find_best_subject = getattr(project, "find_best_subject", None)
    get_subject_report = getattr(project, "get_subject_report", None)

    check(
        "1 subjects_data matches the starter dataset",
        isinstance(data, dict) and data == EXPECTED_DATA,
        f"expected the 10-subject dict from the README, got {type(data).__name__}",
    )
    check(
        "2 three integer session counts per subject",
        isinstance(data, dict)
        and all(
            isinstance(sessions, list)
            and len(sessions) == 3
            and all(isinstance(count, int) for count in sessions)
            for sessions in data.values()
        ),
        "every subject must map to a list of 3 integers",
    )

    ok, average = safe_call(compute_average, [288, 280, 286])
    check(
        "3 compute_average returns 284.67",
        ok
        and isinstance(average, (int, float))
        and abs(average - EXPECTED_AVERAGES["S001"]) < 1e-6,
        f"expected about 284.67, got {average!r}",
    )

    ok, single = safe_call(compute_average, [250])
    check(
        "4 compute_average of one session",
        ok and isinstance(single, (int, float)) and abs(single - 250) < 1e-9,
        f"expected 250.0 for a single session, got {single!r}",
    )

    ok, averages, _ = silent_call(compute_all_averages, data)
    averages_ok = (
        ok
        and isinstance(averages, dict)
        and set(averages) == set(EXPECTED_AVERAGES)
        and all(
            isinstance(averages[subject_id], (int, float))
            and abs(averages[subject_id] - expected) < 1e-6
            for subject_id, expected in EXPECTED_AVERAGES.items()
        )
    )
    check(
        "5 compute_all_averages values",
        averages_ok,
        f"expected one correct average per subject, got {averages!r}",
    )
    check(
        "6 compute_all_averages returns a new dict",
        isinstance(averages, dict) and averages is not data,
        "return a new dict; do not return or edit subjects_data",
    )

    ok, best = safe_call(find_best_subject, EXPECTED_AVERAGES)
    check(
        "7 find_best_subject returns S007",
        ok
        and isinstance(best, tuple)
        and len(best) == 2
        and best[0] == BEST_SUBJECT
        and isinstance(best[1], (int, float))
        and abs(best[1] - EXPECTED_AVERAGES[BEST_SUBJECT]) < 1e-6,
        f'expected ("S007", 287.33), got {best!r}',
    )

    ok, missing = safe_call(get_subject_report, data, "S099")
    check(
        "8 missing subject handled with .get()",
        ok and missing == MISSING_MESSAGE,
        f'expected "{MISSING_MESSAGE}", got {missing!r}',
    )

    ok, report = safe_call(get_subject_report, data, "S001")
    report_ok = (
        ok
        and isinstance(report, str)
        and all(part in report for part in ("288", "280", "286", "284.67"))
    )
    check(
        "9 report shows sessions and average",
        report_ok,
        f"expected all three session counts and 284.67, got {report!r}",
    )

    noisy = []
    calls_ok = True
    for name, fn, args in (
        ("compute_average", compute_average, ([288, 280, 286],)),
        ("compute_all_averages", compute_all_averages, (data,)),
        ("find_best_subject", find_best_subject, (EXPECTED_AVERAGES,)),
        ("get_subject_report", get_subject_report, (data, "S001")),
    ):
        ok, value, printed = silent_call(fn, *args)
        calls_ok = calls_ok and ok
        if printed.strip():
            noisy.append(name)
    print_hint = (
        f"printing inside {noisy}; print only in main()"
        if noisy
        else "the four functions must return values before this check can pass"
    )
    check(
        "10 functions do not print",
        averages_ok and calls_ok and not noisy,
        print_hint,
    )

    check(
        "11 subjects_data is unchanged",
        isinstance(data, dict) and data == snapshot,
        "a function changed the input dict; compute from a copy",
    )

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed == total:
        print("Project complete. Phase 0 is finished.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_checks())
