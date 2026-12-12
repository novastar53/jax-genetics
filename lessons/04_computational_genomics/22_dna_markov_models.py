"""22 DNA Markov models

Theory

A first-order Markov model allows the probability of each symbol to depend on
the previous symbol. An independent model uses the same symbol distribution at
every position.

Build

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

alphabet = "ACGT"
sequence_length = 80
num_training_sequences = 100

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
