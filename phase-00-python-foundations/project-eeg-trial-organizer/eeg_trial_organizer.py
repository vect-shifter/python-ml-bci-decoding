"""Phase 0 project: EEG trial organizer.

Each subject has three session trial counts. Fill in the four functions below,
then run this file:

    python eeg_trial_organizer.py

The grader checks the same functions:

    python check_project.py
"""

subjects_data = {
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


def compute_average(trials_list):
    """Return the average of one subject's session trial counts."""
    # TODO: return the mean of trials_list
    return None


def compute_all_averages(data):
    """Return a new dict mapping each subject ID to its average."""
    # TODO: loop over data.items() and build a new dict
    return None


def find_best_subject(averages):
    """Return (subject_id, average) for the highest average."""
    # TODO: compare the averages and return a tuple
    return None


def get_subject_report(data, subject_id):
    """Return one line of report, or a message when the subject is missing."""
    # TODO: use data.get(subject_id) and format all three sessions
    return None


def main():
    averages = compute_all_averages(subjects_data)
    if averages is None:
        print("compute_all_averages is not implemented yet.")
        print("Finish the four functions in this file, then run it again.")
        return

    print(f"{'Subject':<10}Avg Trials")
    print(f"{'-------':<10}{'----------'}")
    for subject_id, average in averages.items():
        print(f"{subject_id:<10}{average:.2f}")

    best = find_best_subject(averages)
    if best is None:
        print("\nfind_best_subject is not implemented yet.")
    else:
        best_id, best_average = best
        print(f"\nBest subject: {best_id} ({best_average:.2f} avg trials)")

    report = get_subject_report(subjects_data, "S099")
    print(f"Missing check: {report}")


if __name__ == "__main__":
    main()
