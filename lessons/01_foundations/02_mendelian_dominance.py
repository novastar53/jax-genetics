"""02 Mendelian dominance

Theory

A phenotype is an observable trait. With complete dominance, a heterozygote
shares its phenotype with one of the homozygotes. The rule for transmitting
alleles is the same in either dominance scenario.

Build

Reuse the complete-dominance phenotype mapping from the foundations package
and extend it to incomplete dominance. Use your Lesson 1 simulator to produce
the offspring genotypes.

Experiment

Run the AG × AG cross under complete dominance and under incomplete dominance,
where the heterozygote has a third phenotype. Plot the phenotype frequencies
for both settings.

Check your work

Verify that both settings use identical genotype samples. Explain how a change
in the phenotype mapping can change the observed categories.
"""

import jax
import jax.numpy as jnp

from jax_genetics.foundations.dominance import (
    genotype_to_phenotype,
    theoretical_phenotype_probabilities,
)
from jax_genetics.foundations.inheritance import simulate_inheritance

parental_cross = (1, 1)  # AG × AG


def main():
    # Check the complete-dominance mapping on the original test case.
    genotypes = jnp.array([0, 1, 2, 0, 2, 1, 1, 0])
    expected_output = jnp.array([0, 1, 1, 0, 1, 1, 1, 0])
    output = genotype_to_phenotype(genotypes)
    assert jnp.all(jnp.isclose(expected_output, output))

    gm, gf = parental_cross
    genotypes = simulate_inheritance(jax.random.key(0), gm, gf, 100_000)
    complete_phenotypes = genotype_to_phenotype(genotypes)
    complete_theoretical = theoretical_phenotype_probabilities(gm, gf)

    assert complete_phenotypes.shape == genotypes.shape
    print("Theoretical complete-dominance probabilities:", complete_theoretical)

    # TODO: Estimate the empirical complete-dominance phenotype frequencies.
    # TODO: Implement incomplete dominance, reusing these exact genotype samples.
    # TODO: Plot and compare the phenotype frequencies for both settings.


if __name__ == "__main__":
    main()
