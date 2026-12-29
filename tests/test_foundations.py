"""Tests for the completed inheritance and complete-dominance models."""

import jax
import jax.numpy as jnp
import pytest

from jax_genetics.foundations.dominance import (
    genotype_to_phenotype,
    theoretical_phenotype_probabilities,
)
from jax_genetics.foundations.inheritance import (
    estimate_genotype_probabilities,
    simulate_inheritance,
    theoretical_genotype_probabilities,
)


@pytest.mark.parametrize(
    "gm,gf,expected",
    [
        (0, 0, [1.0, 0.0, 0.0]),
        (0, 1, [0.5, 0.5, 0.0]),
        (0, 2, [0.0, 1.0, 0.0]),
        (1, 1, [0.25, 0.5, 0.25]),
        (1, 2, [0.0, 0.5, 0.5]),
        (2, 2, [0.0, 0.0, 1.0]),
    ],
)
def test_parental_crosses(gm, gf, expected):
    expected = jnp.array(expected)
    theoretical = theoretical_genotype_probabilities(gm, gf)
    assert jnp.array_equal(theoretical, expected)
    # Reversing the parents leaves the unphased offspring PMF unchanged.
    assert jnp.array_equal(theoretical_genotype_probabilities(gf, gm), expected)

    key = jax.random.key(0)
    n = 100_000
    offspring = simulate_inheritance(key, gm, gf, n)
    assert offspring.shape == (n,)
    assert jnp.issubdtype(offspring.dtype, jnp.integer)
    assert jnp.all((offspring >= 0) & (offspring <= 2))
    assert jnp.array_equal(simulate_inheritance(key, gm, gf, n), offspring)

    empirical = estimate_genotype_probabilities(offspring)
    assert empirical.shape == (3,)
    assert jnp.isclose(empirical.sum(), 1.0)
    assert jnp.all(empirical[expected == 0] == 0)
    if jnp.max(expected) == 1.0:
        assert jnp.array_equal(empirical, expected)
    else:
        assert jnp.allclose(empirical, expected, atol=0.01, rtol=0.0)

    phenotype_expected = jnp.array([expected[0], expected[1] + expected[2]])
    assert jnp.array_equal(
        theoretical_phenotype_probabilities(gm, gf), phenotype_expected
    )
    phenotypes = genotype_to_phenotype(offspring)
    assert phenotypes.shape == (n,)
    assert jnp.issubdtype(phenotypes.dtype, jnp.integer)
    empirical_phenotypes = jnp.bincount(phenotypes, length=2) / n
    assert jnp.allclose(empirical_phenotypes, phenotype_expected, atol=0.01, rtol=0.0)


def test_complete_dominance_mapping():
    genotypes = jnp.array([0, 1, 2, 0, 2, 1, 1, 0])
    expected = jnp.array([0, 1, 1, 0, 1, 1, 1, 0])
    assert jnp.array_equal(genotype_to_phenotype(genotypes), expected)


def test_complete_dominance_explicit_rule():
    genotypes = jnp.array([0, 1, 2])
    assert jnp.array_equal(
        genotype_to_phenotype(genotypes, dominance="complete"),
        genotype_to_phenotype(genotypes),
    )
    assert jnp.array_equal(
        theoretical_phenotype_probabilities(1, 1, dominance="complete"),
        theoretical_phenotype_probabilities(1, 1),
    )
