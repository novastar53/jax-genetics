"""04 Mutation

Theory

A point substitution changes one symbol in a DNA sequence. A toy substitution
process can model sites independently and treat all three alternate symbols
equally.

Build (implement in src/jax_genetics/foundations/mutation.py)

Generate a short random string over A, C, G, and T. Implement an independent
per-site substitution process and count positions whose symbols changed.

Experiment

Repeat at three substitution probabilities. Plot the distribution of the
fraction of changed symbols across repeated trials.

Check your work

Check that the string length stays fixed, the alphabet stays valid, and a
probability of zero preserves every symbol.
"""

import jax

from jax_genetics.foundations import mutation

alphabet = "ACGT"
sequence_length = 200
substitution_probabilities = (0.0, 0.01, 0.1)


def main():
    key, sequence_key = jax.random.split(jax.random.key(0))
    sequence = mutation.generate_sequence(sequence_key, sequence_length)
    for p in substitution_probabilities:
        key, subkey = jax.random.split(key)
        mutated = mutation.mutate_sequence(subkey, sequence, p)
        print(
            f"p={p}: changed fraction={mutation.mutation_fraction(sequence, mutated)}"
        )

    # TODO: Repeat and plot the distribution of changed fractions.


if __name__ == "__main__":
    main()
