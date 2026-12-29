"""22 DNA Markov models

Theory

A first-order Markov model allows the probability of each symbol to depend on
the previous symbol. An independent model uses the same symbol distribution at
every position.

Build (implement in src/jax_genetics/computational_genomics/dna_markov_models.py)

Generate short artificial nucleotide strings from a chosen transition process.
Fit independent and first-order models from counts, using smoothing for unseen
events.

Experiment

Compare per-symbol log loss on separate artificial strings. Repeat using
strings generated independently and see how the comparison changes.

Check your work

Check that each estimated probability row sums to one. Count transitions within
each string and respect the sequence boundaries.
"""

import jax
import jax.numpy as jnp

from jax_genetics.computational_genomics import dna_markov_models

alphabet = "ACGT"
sequence_length = 80
num_training_sequences = 100


def main():
    train_key, test_key = jax.random.split(jax.random.key(0))
    initial = jnp.full((len(alphabet),), 0.25)
    transitions = (
        jnp.full((len(alphabet), len(alphabet)), 0.1)
        .at[jnp.diag_indices(len(alphabet))]
        .set(0.7)
    )
    training = dna_markov_models.simulate_markov_sequences(
        train_key, initial, transitions, num_training_sequences, sequence_length
    )
    evaluation = dna_markov_models.simulate_markov_sequences(
        test_key, initial, transitions, 100, sequence_length
    )
    independent = dna_markov_models.fit_independent_model(training)
    first, fitted_transitions = dna_markov_models.fit_markov_model(training)
    print(
        "Independent loss:",
        dna_markov_models.independent_log_loss(evaluation, independent),
    )
    print(
        "Markov loss:",
        dna_markov_models.markov_log_loss(evaluation, first, fitted_transitions),
    )

    # TODO: Repeat using strings generated independently.


if __name__ == "__main__":
    main()
