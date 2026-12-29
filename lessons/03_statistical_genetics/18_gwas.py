"""18 GWAS

Theory

A genome-wide association study (GWAS) tests associations between genetic
markers and a trait. Testing many markers makes some small p-values likely by
chance.

Build (implement in src/jax_genetics/statistical_genetics/gwas.py)

Generate a quantitative trait with a small set of known associated markers. Fit
one regression per marker and implement one multiple-testing correction.

Experiment

Make a Manhattan-style plot across synthetic marker positions. Repeat with a
null trait and compare the number of discoveries.

Check your work

Compare called markers with the simulation's ground truth. Report false
discoveries and missed associations.
"""

import jax
import jax.numpy as jnp

from jax_genetics.foundations import snp_genotype_data
from jax_genetics.statistical_genetics import gwas, polygenic_traits

num_markers = 1_000
associated_markers = (50, 300, 700)
familywise_alpha = 0.05


def main():
    genotype_key, trait_key = jax.random.split(jax.random.key(0))
    genotypes = snp_genotype_data.simulate_genotype_matrix(
        genotype_key, jnp.full((num_markers,), 0.3), 500
    )
    effects = jnp.zeros(num_markers).at[jnp.asarray(associated_markers)].set(0.5)
    _, phenotypes = polygenic_traits.simulate_polygenic_trait(
        trait_key, genotypes, effects, 1.0
    )
    estimates, p_values = gwas.scan_markers(genotypes, phenotypes)
    discoveries = gwas.bonferroni_rejections(p_values, familywise_alpha)
    print("Effect estimate and discovery shapes:", estimates.shape, discoveries.shape)

    # TODO: Build the Manhattan plot, compare discoveries to truth, and repeat with a null trait.


if __name__ == "__main__":
    main()
