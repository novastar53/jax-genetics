"""16 Heritability

Theory

Narrow-sense heritability is the fraction of phenotypic variance attributable
to additive genetic variance in a particular population and environment.

Build (implement in src/jax_genetics/statistical_genetics/heritability.py)

Use the simulator from Lesson 15 to choose known genetic and residual variance
settings. Implement a simple estimator for an independent simulated cohort,
such as estimating additive variance from a genomic relationship matrix.

Experiment

Compare the estimator against the known simulation settings across replicates
and sample sizes. Report bias and variation.

Check your work

Check that simulated components have approximately the intended variances.
Explain how environmental noise can change the population-level ratio even with
fixed genetic effects.
"""

import jax

from jax_genetics.statistical_genetics import heritability

target_heritabilities = (0.0, 0.3, 0.7)
cohort_sizes = (200, 500)


def main():
    key = jax.random.key(0)
    for target in target_heritabilities:
        for n in cohort_sizes:
            key, subkey = jax.random.split(key)
            genotypes, genetic, phenotypes = heritability.simulate_heritability_cohort(
                subkey, n, 100, target
            )
            estimate = heritability.estimate_heritability(genotypes, phenotypes)
            print(
                f"target={target}, N={n}, estimate={estimate}, genetic shape={genetic.shape}"
            )

    # TODO: Compare estimates across replicates; report bias and variation.


if __name__ == "__main__":
    main()
