"""19 Population stratification

Theory

Population stratification can induce associations when allele frequencies and
average trait values both differ between groups.

Build (implement in src/jax_genetics/statistical_genetics/population_stratification.py)

Use two simulated groups with distinct allele frequencies and a trait
difference entirely due to a group-level environmental term. Run a marker scan
with and without genotype principal components as covariates.

Experiment

Compare p-value distributions for the two models. Add a planted genetic effect
and see how both models rank that marker.

Check your work

Verify that the first simulation has zero true genetic effects. Explain which
source of confounding the correction is addressing.
"""

import jax
import jax.numpy as jnp

from jax_genetics.population_genetics import ancestry_pca
from jax_genetics.statistical_genetics import gwas, population_stratification

group_sizes = (200, 200)
num_principal_components = 2


def main():
    num_markers = 200
    base = jnp.linspace(0.2, 0.8, num_markers)
    group_frequencies = jnp.stack((base - 0.1, base + 0.1))
    genotypes, phenotypes, groups = (
        population_stratification.simulate_stratified_cohort(
            jax.random.key(0),
            group_sizes,
            group_frequencies,
            (0.0, 1.0),
            jnp.zeros(num_markers),
        )
    )
    scores = ancestry_pca.ancestry_pca(genotypes, num_principal_components)
    _, raw_p = gwas.scan_markers(genotypes, phenotypes)
    _, adjusted_p = gwas.scan_markers(genotypes, phenotypes, covariates=scores)
    print("Group and p-value shapes:", groups.shape, raw_p.shape, adjusted_p.shape)

    # TODO: Plot both p-value distributions and repeat with one planted genetic effect.


if __name__ == "__main__":
    main()
