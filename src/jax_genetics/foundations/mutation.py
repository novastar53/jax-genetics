"""Lesson 04: reusable model exercises for mutation.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def generate_sequence(key, sequence_length):
    """Sample an integer DNA sequence of shape (sequence_length,), bases 0..3."""
    raise NotImplementedError("Lesson 04: generate_sequence")


def mutate_sequence(key, sequence, substitution_probability):
    """Return a same-shape sequence; mutations choose among the other three bases."""
    raise NotImplementedError("Lesson 04: mutate_sequence")


def mutation_fraction(original, mutated):
    """Return the fraction of sites whose symbols differ."""
    raise NotImplementedError("Lesson 04: mutation_fraction")
