"""16 Heritability

Theory

Narrow-sense heritability is the fraction of phenotypic variance attributable
to additive genetic variance in a particular population and environment.

Build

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

target_heritabilities = (0.0, 0.3, 0.7)
cohort_sizes = (200, 500)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
