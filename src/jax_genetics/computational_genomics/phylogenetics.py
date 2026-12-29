"""Lesson 24: reusable model exercises for phylogenetics.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_four_tip_sequences(key, sequence_length, branch_mutation_probability):
    """Return aligned nucleotide sequences from a toy tree with split 01 | 23."""
    raise NotImplementedError("Lesson 24: simulate_four_tip_sequences")


def pairwise_mismatch_distances(sequences):
    """Return a symmetric square matrix of pairwise mismatch fractions."""
    raise NotImplementedError("Lesson 24: pairwise_mismatch_distances")


def infer_four_tip_split(distances):
    """Return an inferred unrooted split as two pairs of tip indices."""
    raise NotImplementedError("Lesson 24: infer_four_tip_split")
