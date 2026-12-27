"""02 Mendelian dominance

Theory

A phenotype is an observable trait. With complete dominance, a heterozygote
shares its phenotype with one of the homozygotes. The rule for transmitting
alleles is the same in either dominance scenario.

Build

Implement a phenotype mapping for the three genotypes of a toy flower-color
trait. Use your Lesson 1 simulator to produce the offspring genotypes.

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

parental_cross = (1, 1)  # AG × AG

def genotype_to_phenotype(genotypes):
    """
    Convert genotypes to phenotypes under complete
    dominance of the G allele.

    Args:
        genotypes: Array of shape (num_individuals,)
                   containing values 0, 1 or 2.

    Returns:
        Array of shape (num_individuals,)
        containing values 0 or 1.
    """
    phenotypes = jnp.astype(genotypes > 0, jnp.int32)
    return phenotypes



if __name__ == "__main__":
    genotypes = jnp.array([0, 1, 2, 0, 2, 1, 1, 0])
    expected_output = jnp.array([0, 1, 1, 0, 1, 1, 1, 0])
    output = genotype_to_phenotype(genotypes)
    assert(jnp.all(jnp.isclose(expected_output, output)))



def theoretical_phenotype_probabilities(
    maternal_genotype,
    paternal_genotype,
):
    """
    Returns:
        Array of shape (2,) containing
        [P(White), P(Purple)].
    """

    from 01_single_locus_inheritance import theoretical_genotype_probabilities

    probabilities = theoretical_genotype_probabilities(maternal_genotype, paternal_genotype)

    p_white = probabilities[0]
    p_purple = probabilities[1] + probabilities[2]
    return jnp.array([p_white, p_purple])