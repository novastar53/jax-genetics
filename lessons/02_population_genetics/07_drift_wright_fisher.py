"""07 Drift and Wright–Fisher

Theory

Genetic drift is a change in allele frequencies caused by finite sampling. A
neutral Wright–Fisher model forms each generation by sampling allele copies
from the preceding generation.

Build

Implement a two-allele Wright–Fisher simulator for a diploid population, with a
fixed population size and no mutation or migration. Record the focal allele
frequency at each generation.

Experiment

Start several replicates from the same frequency. Compare trajectories and the
fraction of replicates reaching fixation or loss under two population sizes.

Check your work

Check that a frequency of either 0 or 1 remains unchanged. Compare the spread
of the two sets of trajectories.
"""

population_sizes = (50, 500)
initial_frequency = 0.5
num_generations = 100

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
