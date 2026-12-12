"""21 Imputation

Theory

Genotype imputation estimates missing genotypes using information from measured
markers or a reference panel. Correlated markers can make some missing
genotypes more predictable.

Build

Make a small synthetic genotype matrix with correlated blocks. Mask entries and
implement an allele-frequency baseline and a predictor that uses nearby
observed markers.

Experiment

Compare the methods at two missingness rates. Score only the masked entries
using dosage error or exact genotype accuracy.

Check your work

Fit both methods using observed entries and a separate reference set if needed.
Inspect errors by marker frequency as well as the aggregate error.
"""

missing_rates = (0.05, 0.2)
num_markers = 60

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
