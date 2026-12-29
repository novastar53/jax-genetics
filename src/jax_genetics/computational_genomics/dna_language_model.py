"""Lesson 28: reusable model exercises for dna language model.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_context_sequences(key, num_sequences, sequence_length, dependency_order):
    """Return artificial nucleotide token sequences with a known context dependency."""
    raise NotImplementedError("Lesson 28: simulate_context_sequences")


def train_next_symbol_model(
    key, training_sequences, validation_sequences, context_length
):
    """Return a fitted JAX next-symbol model and training/validation loss history."""
    raise NotImplementedError("Lesson 28: train_next_symbol_model")


def evaluate_next_symbol_model(model, sequences, context_length):
    """Return held-out per-symbol log loss for a fitted model."""
    raise NotImplementedError("Lesson 28: evaluate_next_symbol_model")
