"""09 Migration and admixture

Theory

Migration can introduce alleles into another population. Admixture occurs when
individuals from previously separated populations reproduce across groups.

Build

Build a two-population simulator with equal population sizes, symmetric
migration, and optional Wright–Fisher sampling.

Experiment

Begin with different allele frequencies and compare zero migration with two
positive rates. Plot the frequency difference over time across replicates.

Check your work

With drift disabled, check that symmetric migration conserves the mean
frequency across the two equally sized populations.
"""

initial_frequencies = (0.2, 0.8)
migration_rates = (0.0, 0.01, 0.1)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
