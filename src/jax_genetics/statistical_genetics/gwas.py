"""Lesson 18: reusable model exercises for gwas.

Implement the functions here; keep experiment drivers and plots in lessons/.
"""


def scan_markers(genotypes, phenotypes, covariates=None):
    """Return effect estimates and p-values, each shape (num_markers,).

    Fit one association regression per marker; optional covariates are rows by individual.
    """
    raise NotImplementedError("Lesson 18: scan_markers")


def bonferroni_rejections(p_values, familywise_alpha):
    """Return a Boolean mask of markers rejected after correction."""
    raise NotImplementedError("Lesson 18: bonferroni_rejections")
