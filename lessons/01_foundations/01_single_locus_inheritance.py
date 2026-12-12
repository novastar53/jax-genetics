"""01 Single-locus inheritance

Theory

DNA stores genetic information. A chromosome is a packaged DNA molecule, and a
gene is a region of DNA that contributes to a functional product. A locus is a
position or region of the genome, an allele is one version of the sequence
there, and a genotype records the alleles an individual carries.

At a toy autosomal locus with alleles A and G, encode a genotype by its number
of G copies. AA is 0, AG is 1, and GG is 2. Each diploid parent transmits one
of its two alleles with equal probability. Assume the two transmissions are
independent.

Build

Implement the function below in JAX. Each parent is encoded as 0, 1, or 2.
Return a JAX array of integer genotype counts with shape `(num_offspring,)` and
values in `{0, 1, 2}`. Use the supplied random key and keep the two parental
transmission draws independent.

Experiment

Simulate 100,000 offspring per cross and plot the observed genotype proportions
alongside the reference probabilities. Label the genotype and probability axes
and use a shared probability scale.

| Parents | P(AA) | P(AG) | P(GG) |
| --- | ---: | ---: | ---: |
| AA × AA | 1 | 0 | 0 |
| AA × AG | 0.5 | 0.5 | 0 |
| AA × GG | 0 | 1 | 0 |
| AG × AG | 0.25 | 0.5 | 0.25 |
| AG × GG | 0 | 0.5 | 0.5 |
| GG × GG | 0 | 0 | 1 |

Check your work

Check the output shape, allowed values, and the three deterministic crosses.
Repeat a nondeterministic cross with fewer offspring and describe what changes
about the agreement with the reference probabilities.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt


def simulate_inheritance(key, maternal_genotype, paternal_genotype, num_offspring):
    maternal_key, paternal_key = jax.random.split(key)
    maternal_alleles = jax.random.bernoulli(
        maternal_key, maternal_genotype / 2.0, shape=(num_offspring,)
    )
    paternal_alleles = jax.random.bernoulli(
        paternal_key, paternal_genotype / 2.0, shape=(num_offspring,)
    )
    offspring_genotypes = maternal_alleles.astype(
        jax.numpy.int32
    ) + paternal_alleles.astype(jax.numpy.int32)
    return offspring_genotypes


def estimate_genotype_probabilities(offspring_genotypes):
    """
    Args:
        offspring_genotypes: Array of shape (num_offspring,)

    Returns:
        Array of shape (3,) containing:
        [P(AA), P(AG), P(GG)]
    """
    counts = jax.numpy.bincount(offspring_genotypes, length=3)
    return counts / len(offspring_genotypes)


def theoretical_genotype_probabilities(
    maternal_genotype,
    paternal_genotype,
):
    """
    Returns:
        Array of shape (3,) containing the exact
        probabilities [P(AA), P(AG), P(GG)].
    """
    p_G_maternal = [1.0 - maternal_genotype / 2.0, maternal_genotype / 2.0]
    p_G_paternal = [1.0 - paternal_genotype / 2.0, paternal_genotype / 2.0]

    p_AA = p_G_maternal[0] * p_G_paternal[0]
    p_AG = p_G_maternal[0] * p_G_paternal[1] + p_G_maternal[1] * p_G_paternal[0]
    p_GG = p_G_maternal[1] * p_G_paternal[1]

    return jax.numpy.array([p_AA, p_AG, p_GG])


def main():
    key = jax.random.key(0)
    num_offspring = 100_000

    parental_crosses = [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
        (2, 2),
    ]

    genotype_labels = ["AA", "AG", "GG"]

    x = jnp.arange(3)
    width = 0.35

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)

    for ax, (gm, gf) in zip(axes.flatten(), parental_crosses):
        key, subkey = jax.random.split(key)

        # Simulate offspring
        offspring = simulate_inheritance(subkey, gm, gf, num_offspring)

        # Estimate empirical probabilities
        empirical = estimate_genotype_probabilities(offspring)

        # Calculate theoretical probabilities
        theoretical = theoretical_genotype_probabilities(gm, gf)

        # Plot distributions
        ax.bar(
            x - width / 2,
            theoretical,
            width,
            label="Theoretical",
            alpha=0.8,
        )

        ax.bar(
            x + width / 2,
            empirical,
            width,
            label="Empirical",
            alpha=0.8,
        )

        ax.set_title(f"{genotype_labels[gm]} × {genotype_labels[gf]}")
        ax.set_xticks(x, genotype_labels)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Offspring genotype")
        ax.set_ylabel("Probability")
        ax.legend()

    fig.suptitle("Single-locus Mendelian inheritance")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
