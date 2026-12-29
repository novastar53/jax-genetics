"""Lesson 02: map inherited genotypes to observable phenotypes."""

import jax.numpy as jnp

from jax_genetics.foundations.inheritance import theoretical_genotype_probabilities


def genotype_to_phenotype(genotypes, dominance="complete"):
    """
    Convert genotypes to phenotype categories under a specified dominance rule.

    Args:
        genotypes: Array of shape (num_individuals,)
                   containing values 0, 1 or 2.
        dominance: "complete" or "incomplete".

    Returns:
        Array of shape (num_individuals,)
        containing values 0 or 1 for complete dominance,
        or 0, 1 or 2 for incomplete dominance.
    """
    if dominance == "incomplete":
        raise NotImplementedError("Lesson 02: incomplete dominance mapping")
    if dominance != "complete":
        raise ValueError(f"Unknown dominance rule: {dominance}")

    phenotypes = jnp.astype(genotypes > 0, jnp.int32)
    return phenotypes


def theoretical_phenotype_probabilities(
    maternal_genotype,
    paternal_genotype,
    dominance="complete",
):
    """Return the exact phenotype PMF for the specified dominance rule.

    Complete dominance: [P(White), P(Purple)].
    Incomplete dominance: [P(White), P(Pale purple), P(Purple)].
    """
    if dominance == "incomplete":
        raise NotImplementedError("Lesson 02: incomplete dominance probabilities")
    if dominance != "complete":
        raise ValueError(f"Unknown dominance rule: {dominance}")

    probabilities = theoretical_genotype_probabilities(
        maternal_genotype, paternal_genotype
    )

    p_white = probabilities[0]
    p_purple = probabilities[1] + probabilities[2]
    return jnp.array([p_white, p_purple])


def estimate_phenotype_probabilities(phenotypes, dominance="complete"):
    """Estimate the empirical phenotype PMF in the same order as the theoretical PMF.

    Return two categories for complete dominance and three for incomplete dominance.
    """
    raise NotImplementedError("Lesson 02: estimate_phenotype_probabilities")
