"""Lesson 08: reusable model exercises for selection.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def selected_allele_frequency(allele_frequency, genotype_weights):
    """Return the focal-allele frequency after genotype-weighted selection.

    genotype_weights are ordered AA, AG, GG.
    """
    raise NotImplementedError("Lesson 08: selected_allele_frequency")


def simulate_selection(
    key, initial_frequency, population_size, num_generations, genotype_weights
):
    """Return a frequency trajectory including the initial frequency.

    Extend the neutral Wright–Fisher model from Lesson 07.
    """
    raise NotImplementedError("Lesson 08: simulate_selection")
