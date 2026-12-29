"""Lesson 11: reusable model exercises for linkage disequilibrium.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_haplotypes(key, haplotype_probabilities, num_haplotypes):
    """Return phased binary allele pairs, shape (num_haplotypes, 2).

    Probabilities follow the order 00, 01, 10, 11.
    """
    raise NotImplementedError("Lesson 11: simulate_haplotypes")


def estimate_ld(haplotypes):
    """Return signed D and r-squared; document the monomorphic-locus convention."""
    raise NotImplementedError("Lesson 11: estimate_ld")
