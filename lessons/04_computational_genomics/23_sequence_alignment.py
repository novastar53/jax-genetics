"""23 Sequence alignment

Theory

An alignment places symbols in correspondence, using gaps where needed. A
scoring scheme assigns values to matches, mismatches, and gaps.

Build (implement in src/jax_genetics/computational_genomics/sequence_alignment.py)

Implement a global pairwise alignment with dynamic programming and traceback.
Begin with the toy strings below.

Experiment

Vary the gap penalty and compare the resulting alignment and score. Test an
identical pair and a pair with one inserted symbol.

Check your work

Recompute the score from the displayed alignment. Verify that removing gaps
recovers both inputs.
"""

from jax_genetics.computational_genomics import sequence_alignment

first_sequence = "ACGTAC"
second_sequence = "AGTACC"
match_score = 2
mismatch_score = -1
gap_score = -2


def main():
    first, second, score = sequence_alignment.align_global(
        first_sequence, second_sequence, match_score, mismatch_score, gap_score
    )
    print(first)
    print(second)
    print("Score:", score)

    # TODO: Vary the gap penalty and test identical strings and one insertion.


if __name__ == "__main__":
    main()
