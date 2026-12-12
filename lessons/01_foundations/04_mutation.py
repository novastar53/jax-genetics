"""04 Mutation

Theory

A point substitution changes one symbol in a DNA sequence. A toy substitution
process can model sites independently and treat all three alternate symbols
equally.

Build

Generate a short random string over A, C, G, and T. Implement an independent
per-site substitution process and count positions whose symbols changed.

Experiment

Repeat at three substitution probabilities. Plot the distribution of the
fraction of changed symbols across repeated trials.

Check your work

Check that the string length stays fixed, the alphabet stays valid, and a
probability of zero preserves every symbol.
"""

alphabet = "ACGT"
sequence_length = 200
substitution_probabilities = (0.0, 0.01, 0.1)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
