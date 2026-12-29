"""08 Selection

Theory

Selection changes allele frequencies when genotypes differ in their expected
contribution to the next generation. Drift can produce frequency changes even
when those contributions are equal.

Build (implement in src/jax_genetics/population_genetics/selection.py)

Extend your drift model with three relative genotype weights for a fictional,
nonpathogenic trait. Define how the weights update the sampling pool before
forming the next generation.

Experiment

Start from the same frequency in both scenarios. Compare replicate trajectories
under equal weights and a modest advantage for one homozygote.

Check your work

Confirm that equal weights reproduce your neutral baseline in distribution.
Explain why a favorable allele can still be lost in a finite population.
"""

import jax

from jax_genetics.population_genetics import selection

neutral_weights = (1.0, 1.0, 1.0)
selection_weights = (1.0, 1.0, 1.1)


def main():
    key = jax.random.key(0)
    for weights in (neutral_weights, selection_weights):
        key, subkey = jax.random.split(key)
        trajectory = selection.simulate_selection(subkey, 0.5, 500, 100, weights)
        print(f"Weights={weights}: final frequency={trajectory[-1]}")

    # TODO: Compare replicated trajectories to the neutral model from Lesson 07.


if __name__ == "__main__":
    main()
