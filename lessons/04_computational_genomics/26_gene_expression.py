"""26 Gene expression

Theory

Gene expression measurements, such as RNA abundance, vary across genes and
conditions. Count measurements can also depend on how deeply a sample was
sequenced.

Build (implement in src/jax_genetics/computational_genomics/gene_expression.py)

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

import jax
import jax.numpy as jnp

from jax_genetics.computational_genomics import gene_expression

num_genes = 40
samples_per_condition = 30


def main():
    depth_key, count_key, split_key = jax.random.split(jax.random.key(0), 3)
    conditions = jnp.repeat(jnp.arange(2), samples_per_condition)
    depths = jax.random.uniform(depth_key, conditions.shape, minval=0.5, maxval=2.0)
    counts = gene_expression.simulate_expression_counts(
        count_key,
        conditions,
        depths,
        jnp.full((num_genes,), 10.0),
        jnp.full((num_genes,), 0.3),
        1.0,
    )
    indices = jax.random.permutation(split_key, len(conditions))
    cutoff = int(0.8 * len(conditions))
    train, test = indices[:cutoff], indices[cutoff:]
    model = gene_expression.fit_expression_model(
        counts[train], conditions[train], depths[train]
    )
    predicted = gene_expression.predict_expression(
        model, conditions[test], depths[test]
    )
    print(
        "Held-out observed and predicted shapes:", counts[test].shape, predicted.shape
    )

    # TODO: Compare a mean-only baseline and residuals, and repeat with increased dispersion.


if __name__ == "__main__":
    main()
