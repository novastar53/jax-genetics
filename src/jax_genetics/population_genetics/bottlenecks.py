"""Lesson 10: reusable model exercises for bottlenecks.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_demographic_history(key, initial_frequencies, population_sizes):
    """Return independent-locus trajectories of shape (len(population_sizes)+1, num_loci).

    population_sizes gives the diploid size used to form each new generation.
    """
    raise NotImplementedError("Lesson 10: simulate_demographic_history")


def summarize_diversity(frequency_trajectories):
    """Return fraction polymorphic and mean expected heterozygosity over loci.

    Return one value per generation for each statistic.
    """
    raise NotImplementedError("Lesson 10: summarize_diversity")
