"""27 Variant effects

Theory

A variant-effect predictor maps information about a reference and an alternate
sequence to a label or score. A simulated label lets you measure what the model
learns from a known rule.

Build (implement in src/jax_genetics/computational_genomics/variant_effects.py)

Create pairs of artificial strings that differ at one symbol and assign labels
with a simple position-dependent rule. Train a small JAX classifier on the toy
labels.

Experiment

Compare it with a baseline that only sees the changed position. Evaluate both
on reference strings held out from training.

Check your work

Group related pairs by reference when splitting the data. Inspect errors to see
where sequence context adds information.
"""

import jax
import jax.numpy as jnp

from jax_genetics.computational_genomics import variant_effects

alphabet = "ACGT"
sequence_length = 24
num_reference_strings = 200


def main():
    data_key, training_key = jax.random.split(jax.random.key(0))
    references, alternates, positions, labels, reference_ids = (
        variant_effects.simulate_variant_pairs(
            data_key, num_reference_strings, sequence_length
        )
    )
    # Split by reference ID, not by individual variant pair.
    cutoff = int(0.8 * num_reference_strings)
    train = [i for i, ref_id in enumerate(reference_ids) if ref_id < cutoff]
    test = [i for i, ref_id in enumerate(reference_ids) if ref_id >= cutoff]
    train_ref = [references[i] for i in train]
    train_alt = [alternates[i] for i in train]
    test_ref = [references[i] for i in test]
    test_alt = [alternates[i] for i in test]
    train_indices, test_indices = (
        jnp.asarray(train, dtype=jnp.int32),
        jnp.asarray(test, dtype=jnp.int32),
    )
    model = variant_effects.train_variant_classifier(
        training_key, train_ref, train_alt, labels[train_indices]
    )
    baseline = variant_effects.fit_position_baseline(
        positions[train_indices], labels[train_indices]
    )
    predictions = variant_effects.predict_variant_probabilities(
        model, test_ref, test_alt
    )
    baseline_predictions = variant_effects.predict_position_baseline(
        baseline, positions[test_indices]
    )
    print(
        "Held-out shapes:",
        predictions.shape,
        baseline_predictions.shape,
        labels[test_indices].shape,
    )

    # TODO: Evaluate both predictors and inspect errors where sequence context matters.


if __name__ == "__main__":
    main()
