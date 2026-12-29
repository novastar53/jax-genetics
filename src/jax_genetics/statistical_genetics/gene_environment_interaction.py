"""Lesson 17: reusable model exercises for gene environment interaction.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def simulate_trait(
    key,
    genotypes,
    environments,
    intercept,
    genetic_effect,
    environmental_effect,
    interaction_effect,
    noise_scale,
):
    """Return quantitative phenotypes from a genotype/environment model."""
    raise NotImplementedError("Lesson 17: simulate_trait")


def fit_interaction_model(genotypes, environments, phenotypes, *, include_interaction):
    """Return fitted regression coefficients in a documented order."""
    raise NotImplementedError("Lesson 17: fit_interaction_model")


def predict_trait(coefficients, genotypes, environments, *, include_interaction):
    """Return predictions from fitted coefficients on evaluation individuals."""
    raise NotImplementedError("Lesson 17: predict_trait")
