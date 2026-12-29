"""24 Phylogenetics

Theory

A phylogenetic tree represents hypothesized evolutionary relationships. A
distance-based method builds a tree from estimated pairwise differences.

Build (implement in src/jax_genetics/computational_genomics/phylogenetics.py)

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

import jax

from jax_genetics.computational_genomics import phylogenetics

num_tips = 4
sequence_lengths = (30, 200)


def main():
    key = jax.random.key(0)
    for length in sequence_lengths:
        key, subkey = jax.random.split(key)
        sequences = phylogenetics.simulate_four_tip_sequences(subkey, length, 0.05)
        assert len(sequences) == num_tips
        distances = phylogenetics.pairwise_mismatch_distances(sequences)
        print(
            f"L={length}: inferred split={phylogenetics.infer_four_tip_split(distances)}"
        )

    # TODO: Repeat to measure reconstruction accuracy for the known split 01 | 23.


if __name__ == "__main__":
    main()
