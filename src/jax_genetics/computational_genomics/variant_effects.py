"""Lesson 27: reusable model exercises for variant effects.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_variant_pairs(key, num_reference_strings, sequence_length):
    """Return reference strings, alternate strings, changed positions, labels, and reference IDs.

    Reference/alternate sequences are lists of strings; positions, labels and IDs
    are arrays. Reference IDs run from zero to num_reference_strings - 1.
    Each pair differs at one symbol; use a documented position/context-dependent rule.
    """
    raise NotImplementedError("Lesson 27: simulate_variant_pairs")


def train_variant_classifier(key, references, alternates, labels):
    """Return a fitted JAX classifier using training pairs only."""
    raise NotImplementedError("Lesson 27: train_variant_classifier")


def predict_variant_probabilities(model, references, alternates):
    """Return one predicted probability per pair."""
    raise NotImplementedError("Lesson 27: predict_variant_probabilities")


def fit_position_baseline(positions, labels):
    """Return a position-only baseline fitted on training pairs."""
    raise NotImplementedError("Lesson 27: fit_position_baseline")


def predict_position_baseline(model, positions):
    """Return position-only baseline probabilities for evaluation pairs."""
    raise NotImplementedError("Lesson 27: predict_position_baseline")
