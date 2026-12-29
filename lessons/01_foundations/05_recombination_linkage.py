"""05 Recombination and linkage

Theory

A haplotype records alleles carried together on the same chromosome.
Recombination can shuffle the combinations passed on by a parent. Closely
linked loci tend to be inherited together.

Build (implement in src/jax_genetics/foundations/recombination_linkage.py)

Model a parent with haplotypes AB and ab. Simulate gametes in a two-locus model
with a configurable recombination fraction.

Experiment

Run fractions of 0, 0.1, and 0.5. Plot the frequencies of the four gamete types
and identify the two recombinant types.

Check your work

Check that there are no recombinant gametes at a fraction of zero and that the
four classes approach equal frequency at 0.5.
"""

import jax
import jax.numpy as jnp

from jax_genetics.foundations import recombination_linkage

parental_haplotypes = jnp.array([[0, 0], [1, 1]])  # AB and ab
recombination_fractions = (0.0, 0.1, 0.5)


def main():
    key = jax.random.key(0)
    for r in recombination_fractions:
        key, subkey = jax.random.split(key)
        gametes = recombination_linkage.simulate_gametes(
            subkey, parental_haplotypes, r, 10_000
        )
        print(f"r={r}: {recombination_linkage.estimate_gamete_frequencies(gametes)}")

    # TODO: Plot the four gamete frequencies and identify recombinant types.


if __name__ == "__main__":
    main()
