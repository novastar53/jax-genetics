"""Phenotype probabilities under complete dominance of the G allele."""

import jax.numpy as jnp

from jax_genetics.foundations.inheritance import theoretical_genotype_probabilities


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


def theoretical_phenotype_probabilities(
    maternal_genotype,
    paternal_genotype,
):
    """
    Returns:
        Array of shape (2,) containing
        [P(White), P(Purple)].
    """

    probabilities = theoretical_genotype_probabilities(
        maternal_genotype, paternal_genotype
    )

    p_white = probabilities[0]
    p_purple = probabilities[1] + probabilities[2]
    return jnp.array([p_white, p_purple])
