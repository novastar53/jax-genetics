"""23 Sequence alignment

Theory

An alignment places symbols in correspondence, using gaps where needed. A
scoring scheme assigns values to matches, mismatches, and gaps.

Build

Implement a global pairwise alignment with dynamic programming and traceback.
Begin with the toy strings below.

Experiment

Vary the gap penalty and compare the resulting alignment and score. Test an
identical pair and a pair with one inserted symbol.

Check your work

Recompute the score from the displayed alignment. Verify that removing gaps
recovers both inputs.
"""

first_sequence = "ACGTAC"
second_sequence = "AGTACC"
match_score = 2
mismatch_score = -1
gap_score = -2

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
