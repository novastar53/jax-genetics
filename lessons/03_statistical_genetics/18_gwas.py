"""18 GWAS

Theory

A genome-wide association study (GWAS) tests associations between genetic
markers and a trait. Testing many markers makes some small p-values likely by
chance.

Build

Generate a quantitative trait with a small set of known associated markers. Fit
one regression per marker and implement one multiple-testing correction.

Experiment

Make a Manhattan-style plot across synthetic marker positions. Repeat with a
null trait and compare the number of discoveries.

Check your work

Compare called markers with the simulation's ground truth. Report false
discoveries and missed associations.
"""

num_markers = 1_000
associated_markers = (50, 300, 700)
familywise_alpha = 0.05

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
