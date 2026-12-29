"""14 Demographic inference

Theory

Different demographic histories can yield overlapping distributions of genetic
summaries. Simulation can show how much information a chosen summary carries
about a parameter.

Build (implement in src/jax_genetics/population_genetics/demographic_inference.py)

Create mock observations from one fixed-size or bottleneck scenario. Implement
a grid search over candidate bottleneck sizes using a distance between observed
and simulated diversity summaries.

Experiment

Generate simulation replicates for each candidate, plot the discrepancy curve,
and repeat using a second mock observation.

Check your work

Record the hidden parameter and compare it with the estimate after inference.
Explain what a flat or noisy discrepancy curve would imply.
"""

import jax
import jax.numpy as jnp

from jax_genetics.population_genetics import demographic_inference

candidate_bottleneck_sizes = (10, 25, 50, 100, 250)


def main():
    observation_key, inference_key = jax.random.split(jax.random.key(0))
    initial_frequencies = jnp.full((100,), 0.5)
    baseline_size = 500
    num_generations = 100
    bottleneck_generations = (20, 40)
    true_size = 25
    start, stop = bottleneck_generations
    sizes = jnp.full((num_generations,), baseline_size).at[start:stop].set(true_size)
    observed = demographic_inference.simulate_diversity_summary(
        observation_key, initial_frequencies, sizes
    )
    discrepancies = demographic_inference.bottleneck_discrepancies(
        inference_key,
        observed,
        candidate_bottleneck_sizes,
        initial_frequencies,
        baseline_size,
        bottleneck_generations,
        num_generations,
        20,
    )
    print("Candidate discrepancies:", discrepancies)

    # TODO: Plot the curve, estimate the size, and repeat with a new observation.


if __name__ == "__main__":
    main()
