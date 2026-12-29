"""09 Migration and admixture

Theory

Migration can introduce alleles into another population. Admixture occurs when
individuals from previously separated populations reproduce across groups.

Build (implement in src/jax_genetics/population_genetics/migration_admixture.py)

Build a two-population simulator with equal population sizes, symmetric
migration, and optional Wright–Fisher sampling.

Experiment

Begin with different allele frequencies and compare zero migration with two
positive rates. Plot the frequency difference over time across replicates.

Check your work

With drift disabled, check that symmetric migration conserves the mean
frequency across the two equally sized populations.
"""

import jax

from jax_genetics.population_genetics import migration_admixture

initial_frequencies = (0.2, 0.8)
migration_rates = (0.0, 0.01, 0.1)


def main():
    key = jax.random.key(0)
    for rate in migration_rates:
        key, subkey = jax.random.split(key)
        trajectory = migration_admixture.simulate_migration(
            subkey, initial_frequencies, rate, 500, 100
        )
        print(f"m={rate}: final frequencies={trajectory[-1]}")

    # TODO: Replicate, plot frequency differences, and compare drift=False.


if __name__ == "__main__":
    main()
