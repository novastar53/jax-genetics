"""17 Gene–environment interaction

Theory

A gene–environment interaction means an association between genotype and a
trait depends on the environment. A regression interaction term allows
different genotype slopes across environmental groups.

Build

Simulate a quantitative trait with genotype, binary environment, and
genotype-by-environment terms. Fit models with and without the interaction.

Experiment

Compare fitted genotype slopes by environment. Repeat with the true interaction
set to zero and compare held-out error for both models.

Check your work

Report whether the fitted slopes recover the simulated pattern. Describe how
rare genotypes or small groups affect the comparison.
"""

interaction_effects = (0.0, 1.0)
num_individuals = 500

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
