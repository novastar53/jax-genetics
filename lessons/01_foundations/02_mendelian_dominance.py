"""02 Mendelian dominance

Theory

A phenotype is an observable trait. With complete dominance, a heterozygote
shares its phenotype with one of the homozygotes. The rule for transmitting
alleles is the same in either dominance scenario.

Build (implement in src/jax_genetics/foundations/dominance.py)

Reuse the complete-dominance phenotype mapping from the foundations package
and extend it to incomplete dominance. Implement the empirical phenotype PMF
and extend the theoretical probabilities to handle both rules. Use your Lesson 1
simulator to produce the offspring genotypes.

Experiment

Run the AG × AG cross under complete dominance and under incomplete dominance,
where the heterozygote has a third phenotype. Plot the phenotype frequencies
for both settings.

Check your work

Verify that both settings use identical genotype samples. Explain how a change
in the phenotype mapping can change the observed categories.
"""

import jax

from jax_genetics.foundations import dominance, inheritance

parental_cross = (1, 1)  # AG × AG
num_offspring = 100_000


def main():
    gm, gf = parental_cross
    genotypes = inheritance.simulate_inheritance(
        jax.random.key(0), gm, gf, num_offspring
    )

    for rule in ("complete", "incomplete"):
        phenotypes = dominance.genotype_to_phenotype(genotypes, dominance=rule)
        expected = dominance.theoretical_phenotype_probabilities(gm, gf, dominance=rule)
        empirical = dominance.estimate_phenotype_probabilities(
            phenotypes, dominance=rule
        )
        print(f"{rule}: observed={empirical}, expected={expected}")

    # TODO: Plot and compare the phenotype frequencies for both settings.


if __name__ == "__main__":
    main()
