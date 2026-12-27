"""Single-locus Mendelian inheritance and genotype probabilities."""

import jax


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
