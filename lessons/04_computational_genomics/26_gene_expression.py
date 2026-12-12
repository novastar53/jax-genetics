"""26 Gene expression

Theory

Gene expression measurements, such as RNA abundance, vary across genes and
conditions. Count measurements can also depend on how deeply a sample was
sequenced.

Build

Simulate an expression count table for fictional genes from condition labels
and sample depth. Fit a count regression or a model on normalized values using
held-out samples.

Experiment

Compare with a mean-only baseline and plot residuals at different sample
depths. Increase the dispersion and re-evaluate.

Check your work

Split by sample before preprocessing. Report how including depth changes
performance when depth varies with condition.
"""

num_genes = 40
samples_per_condition = 30

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
