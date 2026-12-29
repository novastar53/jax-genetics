"""11 Linkage disequilibrium

Theory

Linkage disequilibrium (LD) describes an association between alleles at
different loci. Physical linkage can help preserve LD, and population history
can also generate it.

Build (implement in src/jax_genetics/population_genetics/linkage_disequilibrium.py)

Generate phased two-locus haplotypes under an independent model and an
associated model. Estimate the signed LD measure D and the squared correlation
r².

Experiment

Compare estimates for a range of sample sizes. Plot r² and include replicate
variation under both models.

Check your work

Decide how to report r² when a locus is monomorphic. Check that the independent
case approaches zero as sample size grows.
"""

import jax

from jax_genetics.population_genetics import linkage_disequilibrium

sample_sizes = (100, 500, 2_000)


def main():
    key = jax.random.key(0)
    for probabilities in ((0.25, 0.25, 0.25, 0.25), (0.4, 0.1, 0.1, 0.4)):
        for n in sample_sizes:
            key, subkey = jax.random.split(key)
            haplotypes = linkage_disequilibrium.simulate_haplotypes(
                subkey, probabilities, n
            )
            print(f"N={n}: D, r²={linkage_disequilibrium.estimate_ld(haplotypes)}")

    # TODO: Repeat each setting and plot sampling variability.


if __name__ == "__main__":
    main()
