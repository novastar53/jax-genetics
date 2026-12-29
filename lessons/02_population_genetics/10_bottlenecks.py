"""10 Bottlenecks

Theory

A demographic bottleneck is a period of small population size. Stronger drift
during a bottleneck can remove alleles and reduce diversity.

Build (implement in src/jax_genetics/population_genetics/bottlenecks.py)

Extend the Wright–Fisher simulator to take a population size for each
generation. Track the fraction of polymorphic loci and mean expected
heterozygosity across independent loci.

Experiment

Compare a constant-size population with a population that contracts and then
recovers. Use repeated simulations and mark the bottleneck on each plot.

Check your work

Check that both scenarios start at the same diversity. Explain why census size
can recover without recovering lost variation when mutation and migration are
absent.
"""

import jax
import jax.numpy as jnp

from jax_genetics.population_genetics import bottlenecks

baseline_size = 500
bottleneck_size = 25
bottleneck_generations = (20, 40)


def main():
    key = jax.random.key(0)
    initial_frequencies = jnp.full((100,), 0.5)
    constant_sizes = jnp.full((100,), baseline_size)
    start, stop = bottleneck_generations
    contracted_sizes = constant_sizes.at[start:stop].set(bottleneck_size)

    for name, sizes in (("constant", constant_sizes), ("bottleneck", contracted_sizes)):
        key, subkey = jax.random.split(key)
        trajectories = bottlenecks.simulate_demographic_history(
            subkey, initial_frequencies, sizes
        )
        polymorphic, heterozygosity = bottlenecks.summarize_diversity(trajectories)
        print(name, "final diversity:", polymorphic[-1], heterozygosity[-1])

    # TODO: Replicate and plot diversity trajectories, marking the bottleneck.


if __name__ == "__main__":
    main()
