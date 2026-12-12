"""15 Polygenic traits

Theory

A polygenic trait is influenced by variation at many loci. An additive model
combines marker effects with a residual term.

Build

Simulate a genotype matrix, select markers with effects, and generate a
fictional quantitative trait by combining their contributions with independent
noise.

Experiment

Keep effects and genotypes fixed while changing the noise level. Plot the
resulting trait against its simulated genetic component.

Check your work

Record the number of contributing markers and the variance of each component.
Explain why individual values vary even for the same genetic component.
"""

num_individuals = 500
num_markers = 100
noise_scales = (0.0, 0.5, 2.0)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
