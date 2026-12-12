"""25 DNA motifs

Theory

A motif is a recurring sequence pattern. A position weight matrix can score how
well a window matches the pattern relative to a background model.

Build

Plant short artificial patterns in some synthetic strings. Fit a position
weight matrix from labeled training windows and score sliding windows in
separate strings.

Experiment

Vary the score threshold and compare true detections with false positives.
Repeat with a changed background composition.

Check your work

Check detections against planted positions and include strings without a
planted pattern when measuring false positives.
"""

alphabet = "ACGT"
toy_pattern = "ACTGA"
sequence_length = 80

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
