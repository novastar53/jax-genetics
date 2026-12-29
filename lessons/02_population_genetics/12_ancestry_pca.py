"""12 Ancestry PCA

Theory

Principal component analysis (PCA) finds axes with high variance in a matrix.
In a genotype matrix, population differences in allele frequency can create
structure along those axes.

Build (implement in src/jax_genetics/population_genetics/ancestry_pca.py)

Generate biallelic genotypes for two simulated groups with partially
overlapping allele frequencies. Center and scale polymorphic marker columns and
use a singular value decomposition to obtain the first two individual scores.

Experiment

Plot the scores with the simulated groups as labels. Repeat with a smaller
frequency difference between groups and compare the plots.

Check your work

Handle invariant columns before scaling. Explain which parts of the result
depend on how you generated and sampled the two groups.
"""

import jax
import jax.numpy as jnp

from jax_genetics.population_genetics import ancestry_pca

group_sizes = (100, 100)
num_markers = 200


def main():
    base = jnp.linspace(0.2, 0.8, num_markers)
    group_frequencies = jnp.stack((base - 0.1, base + 0.1))
    genotypes, groups = ancestry_pca.simulate_ancestry_groups(
        jax.random.key(0), group_sizes, group_frequencies
    )
    scores = ancestry_pca.ancestry_pca(genotypes, num_components=2)
    print("Score and label shapes:", scores.shape, groups.shape)

    # TODO: Plot scores by group and repeat with a smaller frequency difference.


if __name__ == "__main__":
    main()
