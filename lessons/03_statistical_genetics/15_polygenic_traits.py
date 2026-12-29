"""15 Polygenic traits

Theory

A polygenic trait is influenced by variation at many loci. An additive model
combines marker effects with a residual term.

Build (implement in src/jax_genetics/statistical_genetics/polygenic_traits.py)

Simulate a genotype matrix, select markers with effects, and generate a
fictional quantitative trait by combining their contributions with independent
noise.

Experiment

Keep effects and genotypes fixed while changing the noise level. Plot the
resulting trait against its simulated genetic component.

Check your work

Record the number of contributing markers and the variance of each component.
Explain why individual values vary even for the same genetic component.
"""

import jax
import jax.numpy as jnp

from jax_genetics.foundations import snp_genotype_data
from jax_genetics.statistical_genetics import polygenic_traits

num_individuals = 500
num_markers = 100
noise_scales = (0.0, 0.5, 2.0)


def main():
    key, genotype_key = jax.random.split(jax.random.key(0))
    frequencies = jnp.full((num_markers,), 0.3)
    genotypes = snp_genotype_data.simulate_genotype_matrix(
        genotype_key, frequencies, num_individuals
    )
    effects = jnp.zeros(num_markers).at[:5].set(0.5)
    for noise_scale in noise_scales:
        key, subkey = jax.random.split(key)
        genetic, phenotype = polygenic_traits.simulate_polygenic_trait(
            subkey, genotypes, effects, noise_scale
        )
        print(
            f"Noise={noise_scale}: component shapes={genetic.shape}, {phenotype.shape}"
        )

    # TODO: Plot the phenotype against its genetic component and compare variances.


if __name__ == "__main__":
    main()
