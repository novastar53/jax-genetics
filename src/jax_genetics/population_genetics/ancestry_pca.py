"""Lesson 12: reusable model exercises for ancestry pca.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_ancestry_groups(key, group_sizes, group_allele_frequencies):
    """Return genotype dosages and group labels for simulated groups.

    The frequency matrix has shape (num_groups, num_markers). Reuse Lesson 06.
    """
    raise NotImplementedError("Lesson 12: simulate_ancestry_groups")


def ancestry_pca(genotypes, num_components=2):
    """Return individual PCA scores, shape (num_individuals, num_components).

    Center and scale polymorphic columns; handle invariant markers explicitly.
    """
    raise NotImplementedError("Lesson 12: ancestry_pca")
