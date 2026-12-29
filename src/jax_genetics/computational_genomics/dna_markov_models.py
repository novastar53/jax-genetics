"""Lesson 22: reusable model exercises for dna markov models.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_markov_sequences(
    key, initial_probabilities, transition_probabilities, num_sequences, sequence_length
):
    """Return integer nucleotide sequences, shape (num_sequences, sequence_length).

    Bases 0..3 stand for A,C,G,T; transition rows are conditional distributions.
    """
    raise NotImplementedError("Lesson 22: simulate_markov_sequences")


def fit_independent_model(sequences, pseudocount=1.0):
    """Return four fitted symbol probabilities."""
    raise NotImplementedError("Lesson 22: fit_independent_model")


def fit_markov_model(sequences, pseudocount=1.0):
    """Return initial-symbol probabilities and a 4 by 4 transition matrix."""
    raise NotImplementedError("Lesson 22: fit_markov_model")


def independent_log_loss(sequences, probabilities):
    """Return held-out per-symbol negative log likelihood (specify units)."""
    raise NotImplementedError("Lesson 22: independent_log_loss")


def markov_log_loss(sequences, initial_probabilities, transition_probabilities):
    """Return held-out per-symbol negative log likelihood, including first symbols."""
    raise NotImplementedError("Lesson 22: markov_log_loss")
