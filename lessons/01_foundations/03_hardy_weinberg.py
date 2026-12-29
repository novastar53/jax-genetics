"""03 Hardy–Weinberg

Theory

An allele frequency counts copies of a particular allele in a population.
Hardy–Weinberg proportions describe the expected genotype frequencies when two
alleles at a locus are sampled independently from the same pool.

Build (implement in src/jax_genetics/foundations/hardy_weinberg.py)

Build a one-locus simulator that forms diploid genotypes by randomly pairing
alleles at a chosen frequency. Write down the three theoretical genotype
proportions before running the simulation.

Experiment

Compare observed and expected frequencies at three allele frequencies and two
population sizes. Plot how sampling variability changes across runs.

Check your work

Check that genotype proportions sum to one and that fixed allele frequencies
produce a single genotype.
"""

import jax

from jax_genetics.foundations import hardy_weinberg, inheritance

allele_frequencies = (0.1, 0.5, 0.9)
population_sizes = (100, 10_000)


def main():
    key = jax.random.key(0)
    for p in allele_frequencies:
        for n in population_sizes:
            key, subkey = jax.random.split(key)
            genotypes = hardy_weinberg.simulate_population(subkey, p, n)
            empirical = inheritance.estimate_genotype_probabilities(genotypes)
            expected = hardy_weinberg.hardy_weinberg_probabilities(p)
            print(f"p={p}, N={n}: observed={empirical}, expected={expected}")

    # TODO: Repeat each setting and plot sampling variability.


if __name__ == "__main__":
    main()
