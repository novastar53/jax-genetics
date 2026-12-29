"""17 Gene–environment interaction

Theory

A gene–environment interaction means an association between genotype and a
trait depends on the environment. A regression interaction term allows
different genotype slopes across environmental groups.

Build (implement in src/jax_genetics/statistical_genetics/gene_environment_interaction.py)

Simulate a quantitative trait with genotype, binary environment, and
genotype-by-environment terms. Fit models with and without the interaction.

Experiment

Compare fitted genotype slopes by environment. Repeat with the true interaction
set to zero and compare held-out error for both models.

Check your work

Report whether the fitted slopes recover the simulated pattern. Describe how
rare genotypes or small groups affect the comparison.
"""

import jax

from jax_genetics.foundations import hardy_weinberg
from jax_genetics.statistical_genetics import gene_environment_interaction

interaction_effects = (0.0, 1.0)
num_individuals = 500


def main():
    key, genotype_key, env_key = jax.random.split(jax.random.key(0), 3)
    genotypes = hardy_weinberg.simulate_population(genotype_key, 0.3, num_individuals)
    environments = jax.random.bernoulli(env_key, 0.5, (num_individuals,))
    for effect in interaction_effects:
        key, subkey = jax.random.split(key)
        trait = gene_environment_interaction.simulate_trait(
            subkey, genotypes, environments, 0.0, 0.5, 0.5, effect, 1.0
        )
        for include in (False, True):
            coefficients = gene_environment_interaction.fit_interaction_model(
                genotypes, environments, trait, include_interaction=include
            )
            print(f"Interaction={effect}, fitted interaction={include}: {coefficients}")

    # TODO: Use independent evaluation samples and compare predictive errors and slopes.


if __name__ == "__main__":
    main()
