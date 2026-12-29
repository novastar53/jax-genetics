"""06 SNP genotype data

Theory

A single-nucleotide polymorphism (SNP) is a position in the genome with
nucleotide variation in a population. A biallelic genotype can be stored as the
count of a chosen allele.

Build (implement in src/jax_genetics/foundations/snp_genotype_data.py)

Generate a matrix with individuals in rows and independent biallelic markers in
columns. Assign each marker its own allele frequency and encode each genotype
as 0, 1, or 2.

Experiment

Compare each marker's input frequency with its frequency estimated from the
matrix. Repeat with more individuals and plot the estimation errors.

Check your work

Check the matrix shape and valid genotype range. State which assumptions make
the markers independent in this dataset.
"""

import jax
import jax.numpy as jnp

from jax_genetics.foundations import snp_genotype_data

num_individuals = 200
num_markers = 50


def main():
    frequencies = jnp.linspace(0.05, 0.95, num_markers)
    genotypes = snp_genotype_data.simulate_genotype_matrix(
        jax.random.key(0), frequencies, num_individuals
    )
    estimated = snp_genotype_data.estimate_allele_frequencies(genotypes)
    print("Input and estimated frequencies:", frequencies[:5], estimated[:5])

    # TODO: Repeat with more individuals and plot estimation errors.


if __name__ == "__main__":
    main()
