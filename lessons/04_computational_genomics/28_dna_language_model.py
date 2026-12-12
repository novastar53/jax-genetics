"""28 DNA language model

Theory

A language model estimates symbol probabilities conditioned on preceding
symbols. Held-out log loss measures how well the probabilities describe unseen
strings.

Build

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

alphabet = "ACGT"
sequence_length = 64
context_lengths = (1, 4)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
