"""Lesson 21: reusable model exercises for imputation.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_correlated_genotypes(key, num_individuals, num_markers, block_size):
    """Return diploid dosages with within-block marker correlation."""
    raise NotImplementedError("Lesson 21: simulate_correlated_genotypes")


def mask_genotypes(key, genotypes, missing_rate):
    """Return masked genotypes (missing=-1) and a Boolean mask of hidden entries."""
    raise NotImplementedError("Lesson 21: mask_genotypes")


def impute_by_frequency(masked_genotypes):
    """Return predicted dosages using only observed entries."""
    raise NotImplementedError("Lesson 21: impute_by_frequency")


def impute_from_neighbors(masked_genotypes, reference_genotypes):
    """Return predicted dosages using neighboring markers and a separate reference set."""
    raise NotImplementedError("Lesson 21: impute_from_neighbors")
