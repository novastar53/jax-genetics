"""24 Phylogenetics

Theory

A phylogenetic tree represents hypothesized evolutionary relationships. A
distance-based method builds a tree from estimated pairwise differences.

Build

Construct a pairwise mismatch-distance matrix from aligned artificial strings.
Implement a distance-based tree builder and test it on simulated descendants of
a four-tip tree.

Experiment

Compare reconstructed splits with the known splits after changing the amount of
sequence information. Record the fraction of replicates with the correct split.

Check your work

Check that the distance matrix is symmetric with a zero diagonal. Describe how
short strings or tied distances affect the result.
"""

num_tips = 4
sequence_lengths = (30, 200)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
