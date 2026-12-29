"""21 Imputation

Theory

Genotype imputation estimates missing genotypes using information from measured
markers or a reference panel. Correlated markers can make some missing
genotypes more predictable.

Build (implement in src/jax_genetics/statistical_genetics/imputation.py)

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

import jax

from jax_genetics.statistical_genetics import imputation

missing_rates = (0.05, 0.2)
num_markers = 60


def main():
    key, data_key, reference_key = jax.random.split(jax.random.key(0), 3)
    genotypes = imputation.simulate_correlated_genotypes(data_key, 200, num_markers, 5)
    reference = imputation.simulate_correlated_genotypes(
        reference_key, 200, num_markers, 5
    )
    for rate in missing_rates:
        key, subkey = jax.random.split(key)
        masked, hidden = imputation.mask_genotypes(subkey, genotypes, rate)
        baseline = imputation.impute_by_frequency(masked)
        neighbors = imputation.impute_from_neighbors(masked, reference)
        print(
            f"Rate={rate}: shapes={hidden.shape}, {baseline.shape}, {neighbors.shape}"
        )

    # TODO: Score only hidden entries and compare accuracy/error by marker frequency.


if __name__ == "__main__":
    main()
