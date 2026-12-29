"""Lesson 25: reusable model exercises for dna motifs.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_motif_sequences(
    key,
    num_sequences,
    sequence_length,
    pattern,
    background_probabilities,
    motif_probability,
):
    """Return a list of DNA strings and a position array (-1 for no motif)."""
    raise NotImplementedError("Lesson 25: simulate_motif_sequences")


def fit_pwm(labeled_windows, background_probabilities, pseudocount=1.0):
    """Return a position weight matrix of shape (motif_length, 4) from equal-length strings."""
    raise NotImplementedError("Lesson 25: fit_pwm")


def score_windows(sequences, pwm):
    """Return scores for every valid sliding window in each sequence."""
    raise NotImplementedError("Lesson 25: score_windows")
