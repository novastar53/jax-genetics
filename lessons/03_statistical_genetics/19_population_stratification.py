"""19 Population stratification

Theory

Population stratification can induce associations when allele frequencies and
average trait values both differ between groups.

Build

Use two simulated groups with distinct allele frequencies and a trait
difference entirely due to a group-level environmental term. Run a marker scan
with and without genotype principal components as covariates.

Experiment

Compare p-value distributions for the two models. Add a planted genetic effect
and see how both models rank that marker.

Check your work

Verify that the first simulation has zero true genetic effects. Explain which
source of confounding the correction is addressing.
"""

group_sizes = (200, 200)
num_principal_components = 2

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
