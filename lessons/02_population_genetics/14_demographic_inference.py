"""14 Demographic inference

Theory

Different demographic histories can yield overlapping distributions of genetic
summaries. Simulation can show how much information a chosen summary carries
about a parameter.

Build

Create mock observations from one fixed-size or bottleneck scenario. Implement
a grid search over candidate bottleneck sizes using a distance between observed
and simulated diversity summaries.

Experiment

Generate simulation replicates for each candidate, plot the discrepancy curve,
and repeat using a second mock observation.

Check your work

Record the hidden parameter and compare it with the estimate after inference.
Explain what a flat or noisy discrepancy curve would imply.
"""

candidate_bottleneck_sizes = (10, 25, 50, 100, 250)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
