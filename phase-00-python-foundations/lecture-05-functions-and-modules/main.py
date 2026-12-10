"""Use the helpers from utils.py in a second file.

Run this file from this folder:

    python main.py
"""

from utils import compute_mean, describe_trials, filter_valid

scores = [72, 85, -1, 91, 105, 88]
valid_scores = filter_valid(scores)

print(f"Valid scores: {valid_scores}")
print(f"Average:      {compute_mean(valid_scores):.2f}")

trials = [288, 280, 286]
print(f"Session log:  {describe_trials(trials)}")
print(f"Raw scores:   {scores}")
