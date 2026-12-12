"""05 Recombination and linkage

Theory

A haplotype records alleles carried together on the same chromosome.
Recombination can shuffle the combinations passed on by a parent. Closely
linked loci tend to be inherited together.

Build

Model a parent with haplotypes AB and ab. Simulate gametes in a two-locus model
with a configurable recombination fraction.

Experiment

Run fractions of 0, 0.1, and 0.5. Plot the frequencies of the four gamete types
and identify the two recombinant types.

Check your work

Check that there are no recombinant gametes at a fraction of zero and that the
four classes approach equal frequency at 0.5.
"""

parental_haplotypes = ("AB", "ab")
recombination_fractions = (0.0, 0.1, 0.5)

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
