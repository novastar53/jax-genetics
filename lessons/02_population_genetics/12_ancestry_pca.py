"""12 Ancestry PCA

Theory

Principal component analysis (PCA) finds axes with high variance in a matrix.
In a genotype matrix, population differences in allele frequency can create
structure along those axes.

Build

Generate biallelic genotypes for two simulated groups with partially
overlapping allele frequencies. Center and scale polymorphic marker columns and
use a singular value decomposition to obtain the first two individual scores.

Experiment

Plot the scores with the simulated groups as labels. Repeat with a smaller
frequency difference between groups and compare the plots.

Check your work

Handle invariant columns before scaling. Explain which parts of the result
depend on how you generated and sampled the two groups.
"""

group_sizes = (100, 100)
num_markers = 200

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
