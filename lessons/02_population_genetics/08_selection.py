"""08 Selection

Theory

Selection changes allele frequencies when genotypes differ in their expected
contribution to the next generation. Drift can produce frequency changes even
when those contributions are equal.

Build

Extend your drift model with three relative genotype weights for a fictional,
nonpathogenic trait. Define how the weights update the sampling pool before
forming the next generation.

Experiment

Start from the same frequency in both scenarios. Compare replicate trajectories
under equal weights and a modest advantage for one homozygote.

Check your work

Confirm that equal weights reproduce your neutral baseline in distribution.
Explain why a favorable allele can still be lost in a finite population.
"""

neutral_weights = (1.0, 1.0, 1.0)
selection_weights = (1.0, 1.0, 1.1)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
