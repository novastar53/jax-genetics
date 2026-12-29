"""25 DNA motifs

Theory

A motif is a recurring sequence pattern. A position weight matrix can score how
well a window matches the pattern relative to a background model.

Build (implement in src/jax_genetics/computational_genomics/dna_motifs.py)

Plant short artificial patterns in some synthetic strings. Fit a position
weight matrix from labeled training windows and score sliding windows in
separate strings.

Experiment

Vary the score threshold and compare true detections with false positives.
Repeat with a changed background composition.

Check your work

Check detections against planted positions and include strings without a
planted pattern when measuring false positives.
"""

import jax
import jax.numpy as jnp

from jax_genetics.computational_genomics import dna_motifs

alphabet = "ACGT"
toy_pattern = "ACTGA"
sequence_length = 80


def main():
    train_key, test_key = jax.random.split(jax.random.key(0))
    background = jnp.full((len(alphabet),), 0.25)
    training, positions = dna_motifs.simulate_motif_sequences(
        train_key, 100, sequence_length, toy_pattern, background, 0.5
    )
    evaluation, evaluation_positions = dna_motifs.simulate_motif_sequences(
        test_key, 100, sequence_length, toy_pattern, background, 0.5
    )
    # The true positions are available only for labeled training examples.
    labeled_windows = [
        sequence[int(pos) : int(pos) + len(toy_pattern)]
        for sequence, pos in zip(training, positions)
        if pos >= 0
    ]
    pwm = dna_motifs.fit_pwm(labeled_windows, background)
    scores = dna_motifs.score_windows(evaluation, pwm)
    print(
        "Score and evaluation position shapes:",
        scores.shape,
        evaluation_positions.shape,
    )

    # TODO: Compare detections at different thresholds and background compositions.


if __name__ == "__main__":
    main()
