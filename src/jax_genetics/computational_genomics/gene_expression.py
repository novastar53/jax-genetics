"""Lesson 26: reusable model exercises for gene expression.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_expression_counts(
    key, conditions, sample_depths, baseline_rates, condition_effects, dispersion
):
    """Return a count matrix of shape (num_samples, num_genes)."""
    raise NotImplementedError("Lesson 26: simulate_expression_counts")


def fit_expression_model(counts, conditions, sample_depths):
    """Fit a count or normalized-expression model using training samples only."""
    raise NotImplementedError("Lesson 26: fit_expression_model")


def predict_expression(model, conditions, sample_depths):
    """Return predicted expression measurements using a fitted model."""
    raise NotImplementedError("Lesson 26: predict_expression")
