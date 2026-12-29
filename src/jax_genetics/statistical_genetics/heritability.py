"""Lesson 16: reusable model exercises for heritability.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_heritability_cohort(
    key, num_individuals, num_markers, target_heritability
):
    """Return genotypes, additive genetic component, and quantitative phenotype.

    Use Lesson 15; choose genetic and residual variances for the target ratio.
    """
    raise NotImplementedError("Lesson 16: simulate_heritability_cohort")


def estimate_heritability(genotypes, phenotypes):
    """Estimate the narrow-sense heritability of a simulated cohort.

    Choose and document an additive variance estimator, e.g. one based on a GRM.
    """
    raise NotImplementedError("Lesson 16: estimate_heritability")
