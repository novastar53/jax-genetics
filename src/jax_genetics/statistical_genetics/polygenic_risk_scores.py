"""Lesson 20: reusable model exercises for polygenic risk scores.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_risk_cohort(key, num_individuals, allele_frequencies, effects, intercept):
    """Return genotype dosages and a fictional binary outcome from an additive liability."""
    raise NotImplementedError("Lesson 20: simulate_risk_cohort")


def fit_score_weights(genotypes, outcomes):
    """Return fitted marker weights and intercept using training data only."""
    raise NotImplementedError("Lesson 20: fit_score_weights")


def predict_risk(genotypes, weights, intercept):
    """Return one predicted risk per individual using fixed fitted parameters."""
    raise NotImplementedError("Lesson 20: predict_risk")
