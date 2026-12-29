"""Lesson 14: reusable model exercises for demographic inference.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_diversity_summary(key, initial_frequencies, population_sizes):
    """Return a documented vector of summary statistics from a demographic history.

    Reuse the simulator and diversity summaries from Lesson 10.
    """
    raise NotImplementedError("Lesson 14: simulate_diversity_summary")


def bottleneck_discrepancies(
    key,
    observed_summary,
    candidate_sizes,
    initial_frequencies,
    baseline_size,
    bottleneck_generations,
    num_generations,
    num_replicates,
):
    """Return one discrepancy per candidate size using replicated simulations.

    Define the distance and aggregation rule; report uncertainty in the experiment.
    """
    raise NotImplementedError("Lesson 14: bottleneck_discrepancies")
