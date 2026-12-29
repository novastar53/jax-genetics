"""28 DNA language model

Theory

A language model estimates symbol probabilities conditioned on preceding
symbols. Held-out log loss measures how well the probabilities describe unseen
strings.

Build (implement in src/jax_genetics/computational_genomics/dna_language_model.py)

Train a small next-symbol predictor in JAX on short artificial nucleotide
strings with a known dependency pattern. Use Lesson 22's first-order Markov
model as a baseline.

Experiment

Compare held-out per-symbol log loss when the relevant context is one symbol
versus several symbols. Plot training and validation loss for your predictor.

Check your work

Split by whole string before building training windows. Explain at which
context lengths your model improves on the Markov baseline.
"""

import jax

from jax_genetics.computational_genomics import dna_language_model, dna_markov_models

alphabet = "ACGT"
sequence_length = 64
context_lengths = (1, 4)


def main():
    train_key, validation_key, test_key, model_key = jax.random.split(
        jax.random.key(0), 4
    )
    training = dna_language_model.simulate_context_sequences(
        train_key, 200, sequence_length, 4
    )
    validation = dna_language_model.simulate_context_sequences(
        validation_key, 100, sequence_length, 4
    )
    evaluation = dna_language_model.simulate_context_sequences(
        test_key, 100, sequence_length, 4
    )
    initial, transitions = dna_markov_models.fit_markov_model(training)
    baseline = dna_markov_models.markov_log_loss(evaluation, initial, transitions)
    print("Markov baseline loss:", baseline)

    for context in context_lengths:
        model_key, subkey = jax.random.split(model_key)
        model, history = dna_language_model.train_next_symbol_model(
            subkey, training, validation, context
        )
        loss = dna_language_model.evaluate_next_symbol_model(model, evaluation, context)
        print(f"Context={context}: held-out loss={loss}, history={history}")

    # TODO: Plot training and validation losses and repeat with true dependency order one.


if __name__ == "__main__":
    main()
