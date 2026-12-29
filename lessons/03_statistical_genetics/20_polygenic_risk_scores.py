"""20 Polygenic risk scores

Theory

A polygenic score combines genotype counts using estimated marker weights. Its
performance can change when the target population differs from the training
population.

Build (implement in src/jax_genetics/statistical_genetics/polygenic_risk_scores.py)

Simulate a binary outcome with a known additive liability. Estimate marker
weights on a training cohort and implement an additive score evaluated in
independent cohorts.

Experiment

Compare discrimination and calibration in one cohort from the training
distribution and another with shifted marker frequencies or outcome prevalence.

Check your work

Keep weight estimation and evaluation samples separate. Compare with a
constant-risk baseline and describe which metric changes under the shift.
"""

import jax
import jax.numpy as jnp

from jax_genetics.statistical_genetics import polygenic_risk_scores

training_size = 1_000
evaluation_size = 500


def main():
    train_key, test_key, shifted_key = jax.random.split(jax.random.key(0), 3)
    frequencies = jnp.full((50,), 0.3)
    effects = jnp.zeros(50).at[:5].set(0.4)
    training_x, training_y = polygenic_risk_scores.simulate_risk_cohort(
        train_key, training_size, frequencies, effects, -1.0
    )
    weights, intercept = polygenic_risk_scores.fit_score_weights(training_x, training_y)
    for key, p in ((test_key, frequencies), (shifted_key, frequencies + 0.15)):
        x, y = polygenic_risk_scores.simulate_risk_cohort(
            key, evaluation_size, p, effects, -1.0
        )
        risks = polygenic_risk_scores.predict_risk(x, weights, intercept)
        print("Evaluation shapes:", y.shape, risks.shape)

    # TODO: Compare discrimination, calibration and a constant-risk baseline.


if __name__ == "__main__":
    main()
