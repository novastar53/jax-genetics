"""Lesson 05: reusable model exercises for recombination linkage.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_gametes(key, parental_haplotypes, recombination_fraction, num_gametes):
    """Sample gametes of shape (num_gametes, 2) from two phased binary haplotypes.

    parental_haplotypes has shape (2, 2); columns are the two loci, and
    recombination_fraction is between 0 and 0.5.
    """
    raise NotImplementedError("Lesson 05: simulate_gametes")


def estimate_gamete_frequencies(gametes):
    """Return frequencies in the order 00, 01, 10, 11."""
    raise NotImplementedError("Lesson 05: estimate_gamete_frequencies")
