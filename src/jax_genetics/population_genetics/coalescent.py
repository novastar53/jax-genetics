"""Lesson 13: reusable model exercises for coalescent.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_coalescent(key, num_lineages):
    """Return merger waiting times and pairs of lineage IDs in backward order.

    Waiting times have shape (num_lineages-1,), pairs (num_lineages-1, 2).
    Initial IDs are 0..num_lineages-1; merged ancestors get successive IDs.
    """
    raise NotImplementedError("Lesson 13: simulate_coalescent")
