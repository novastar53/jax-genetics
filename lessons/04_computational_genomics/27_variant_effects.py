"""27 Variant effects

Theory

A variant-effect predictor maps information about a reference and an alternate
sequence to a label or score. A simulated label lets you measure what the model
learns from a known rule.

Build

Create pairs of artificial strings that differ at one symbol and assign labels
with a simple position-dependent rule. Train a small JAX classifier on the toy
labels.

Experiment

Compare it with a baseline that only sees the changed position. Evaluate both
on reference strings held out from training.

Check your work

Group related pairs by reference when splitting the data. Inspect errors to see
where sequence context adds information.
"""

alphabet = "ACGT"
sequence_length = 24
num_reference_strings = 200

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
