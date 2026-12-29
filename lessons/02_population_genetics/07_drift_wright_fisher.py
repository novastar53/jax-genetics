"""07 Drift and Wright–Fisher

Theory

Genetic drift is a change in allele frequencies caused by finite sampling. A
neutral Wright–Fisher model forms each generation by sampling allele copies
from the preceding generation.

Build (implement in src/jax_genetics/population_genetics/drift_wright_fisher.py)

Implement a two-allele Wright–Fisher simulator for a diploid population, with a
fixed population size and no mutation or migration. Record the focal allele
frequency at each generation.

Experiment

Start several replicates from the same frequency. Compare trajectories and the
fraction of replicates reaching fixation or loss under two population sizes.

Check your work

Check that a frequency of either 0 or 1 remains unchanged. Compare the spread
of the two sets of trajectories.
"""

import jax

from jax_genetics.population_genetics import drift_wright_fisher

population_sizes = (50, 500)
initial_frequency = 0.5
num_generations = 100


def main():
    key = jax.random.key(0)
    for n in population_sizes:
        key, subkey = jax.random.split(key)
        trajectory = drift_wright_fisher.simulate_wright_fisher(
            subkey, initial_frequency, n, num_generations
        )
        print(f"N={n}: final frequency={trajectory[-1]}")

    # TODO: Repeat across independent keys, plot trajectories and report fixation/loss.


if __name__ == "__main__":
    main()
