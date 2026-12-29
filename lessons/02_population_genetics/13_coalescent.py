"""13 Coalescent

Theory

Two sampled lineages coalesce when they share an ancestor going backward in
time. The resulting genealogy describes relationships among the sampled copies
of a locus.

Build (implement in src/jax_genetics/population_genetics/coalescent.py)

Implement a neutral, constant-size coalescent in scaled time. Record the
waiting time and selected pair of lineages at each merger.

Experiment

Compare the distribution of times to the most recent common ancestor for
several sample sizes. Draw one simulated genealogy.

Check your work

Confirm that a genealogy with n sampled lineages contains n − 1 mergers and
that waiting times are nonnegative.
"""

import jax

from jax_genetics.population_genetics import coalescent

sample_sizes = (2, 5, 20)
num_replicates = 200


def main():
    key = jax.random.key(0)
    for n in sample_sizes:
        key, subkey = jax.random.split(key)
        waiting_times, pairs = coalescent.simulate_coalescent(subkey, n)
        print(f"n={n}: MRCA time={waiting_times.sum()}, mergers={len(pairs)}")

    # TODO: Run num_replicates for each n; plot MRCA times and draw one genealogy.


if __name__ == "__main__":
    main()
