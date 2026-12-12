"""10 Bottlenecks

Theory

A demographic bottleneck is a period of small population size. Stronger drift
during a bottleneck can remove alleles and reduce diversity.

Build

Extend the Wright–Fisher simulator to take a population size for each
generation. Track the fraction of polymorphic loci and mean expected
heterozygosity across independent loci.

Experiment

Compare a constant-size population with a population that contracts and then
recovers. Use repeated simulations and mark the bottleneck on each plot.

Check your work

Check that both scenarios start at the same diversity. Explain why census size
can recover without recovering lost variation when mutation and migration are
absent.
"""

baseline_size = 500
bottleneck_size = 25
bottleneck_generations = (20, 40)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
