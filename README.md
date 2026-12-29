# JAX Genetics

Learn genetic modeling by building one small model per lesson. Read the short theory section, implement the model, change one assumption or parameter, and compare the outcomes. You can start without a genetics background. The exercises assume basic Python and probability.

## Getting started

Install uv and run these commands from the project root. The project selects Python 3.12 via `.python-version`.

```bash
uv sync --locked
uv run pytest
uv run python lessons/01_foundations/01_single_locus_inheritance.py
```

All exercises and experiments are regular Python files; no notebooks are required.

## How to work through a lesson

1. Open the numbered experiment in `lessons/` and read its theory, build, and experiment instructions.
2. Implement the reusable simulator, estimator, or model functions in the corresponding `src/jax_genetics/` module. Unfinished starter functions raise `NotImplementedError`. Implement them incrementally, and reuse earlier models rather than copying their definitions.
3. Use the numbered experiment's `main()` to call the library functions, set parameters, run comparisons, print metrics, and plot results. Experiment scripts should not define new model algorithms. Additional experiment TODOs are left for the learner.
4. Run the experiment with `uv run python <lesson-path>` and explain its results. Keep the random seed when you want to repeat a run. Add unit tests for finished library functionality, then run `uv run pytest`.

Save downloaded datasets under `data/` and local outputs under `results/`; Git ignores both directories' contents.

## Course map

### Foundations

| Experiment | Library code | Model or experiment |
| --- | --- | --- |
| [01 Single-locus inheritance](lessons/01_foundations/01_single_locus_inheritance.py) | [`inheritance.py`](src/jax_genetics/foundations/inheritance.py) | Simulate inheritance at one locus. |
| [02 Mendelian dominance](lessons/01_foundations/02_mendelian_dominance.py) | [`dominance.py`](src/jax_genetics/foundations/dominance.py) | Map inherited genotypes to observable traits. |
| [03 Hardy–Weinberg](lessons/01_foundations/03_hardy_weinberg.py) | [`hardy_weinberg.py`](src/jax_genetics/foundations/hardy_weinberg.py) | Compare genotype frequencies with a random-mating baseline. |
| [04 Mutation](lessons/01_foundations/04_mutation.py) | [`mutation.py`](src/jax_genetics/foundations/mutation.py) | Measure substitutions in artificial strings. |
| [05 Recombination and linkage](lessons/01_foundations/05_recombination_linkage.py) | [`recombination_linkage.py`](src/jax_genetics/foundations/recombination_linkage.py) | Simulate transmission across two linked loci. |
| [06 SNP genotype data](lessons/01_foundations/06_snp_genotype_data.py) | [`snp_genotype_data.py`](src/jax_genetics/foundations/snp_genotype_data.py) | Generate and summarize a synthetic genotype matrix. |

### Population genetics

| Experiment | Library code | Model or experiment |
| --- | --- | --- |
| [07 Drift and Wright–Fisher](lessons/02_population_genetics/07_drift_wright_fisher.py) | [`drift_wright_fisher.py`](src/jax_genetics/population_genetics/drift_wright_fisher.py) | Simulate allele-frequency changes in a finite population. |
| [08 Selection](lessons/02_population_genetics/08_selection.py) | [`selection.py`](src/jax_genetics/population_genetics/selection.py) | Compare a simple selection model with a neutral baseline. |
| [09 Migration and admixture](lessons/02_population_genetics/09_migration_admixture.py) | [`migration_admixture.py`](src/jax_genetics/population_genetics/migration_admixture.py) | Model allele exchange between two populations. |
| [10 Bottlenecks](lessons/02_population_genetics/10_bottlenecks.py) | [`bottlenecks.py`](src/jax_genetics/population_genetics/bottlenecks.py) | Track diversity through a temporary reduction in population size. |
| [11 Linkage disequilibrium](lessons/02_population_genetics/11_linkage_disequilibrium.py) | [`linkage_disequilibrium.py`](src/jax_genetics/population_genetics/linkage_disequilibrium.py) | Measure nonrandom association between alleles at two loci. |
| [12 Ancestry PCA](lessons/02_population_genetics/12_ancestry_pca.py) | [`ancestry_pca.py`](src/jax_genetics/population_genetics/ancestry_pca.py) | Explore structure in a synthetic genotype matrix. |
| [13 Coalescent](lessons/02_population_genetics/13_coalescent.py) | [`coalescent.py`](src/jax_genetics/population_genetics/coalescent.py) | Simulate ancestry backward in time. |
| [14 Demographic inference](lessons/02_population_genetics/14_demographic_inference.py) | [`demographic_inference.py`](src/jax_genetics/population_genetics/demographic_inference.py) | Infer a toy demographic parameter by comparing simulations. |

### Statistical genetics

| Experiment | Library code | Model or experiment |
| --- | --- | --- |
| [15 Polygenic traits](lessons/03_statistical_genetics/15_polygenic_traits.py) | [`polygenic_traits.py`](src/jax_genetics/statistical_genetics/polygenic_traits.py) | Simulate a quantitative trait influenced by many loci. |
| [16 Heritability](lessons/03_statistical_genetics/16_heritability.py) | [`heritability.py`](src/jax_genetics/statistical_genetics/heritability.py) | Estimate the variance fraction attributable to additive genetics. |
| [17 Gene–environment interaction](lessons/03_statistical_genetics/17_gene_environment_interaction.py) | [`gene_environment_interaction.py`](src/jax_genetics/statistical_genetics/gene_environment_interaction.py) | Fit a regression in which an allele's effect varies by environment. |
| [18 GWAS](lessons/03_statistical_genetics/18_gwas.py) | [`gwas.py`](src/jax_genetics/statistical_genetics/gwas.py) | Scan markers for association with a synthetic trait. |
| [19 Population stratification](lessons/03_statistical_genetics/19_population_stratification.py) | [`population_stratification.py`](src/jax_genetics/statistical_genetics/population_stratification.py) | Test how population structure can confound association scans. |
| [20 Polygenic risk scores](lessons/03_statistical_genetics/20_polygenic_risk_scores.py) | [`polygenic_risk_scores.py`](src/jax_genetics/statistical_genetics/polygenic_risk_scores.py) | Evaluate an additive score on a fictional binary outcome. |
| [21 Imputation](lessons/03_statistical_genetics/21_imputation.py) | [`imputation.py`](src/jax_genetics/statistical_genetics/imputation.py) | Recover intentionally hidden genotypes. |

### Computational genomics and ML

| Experiment | Library code | Model or experiment |
| --- | --- | --- |
| [22 DNA Markov models](lessons/04_computational_genomics/22_dna_markov_models.py) | [`dna_markov_models.py`](src/jax_genetics/computational_genomics/dna_markov_models.py) | Compare sequence models on artificial DNA strings. |
| [23 Sequence alignment](lessons/04_computational_genomics/23_sequence_alignment.py) | [`sequence_alignment.py`](src/jax_genetics/computational_genomics/sequence_alignment.py) | Align two short artificial strings. |
| [24 Phylogenetics](lessons/04_computational_genomics/24_phylogenetics.py) | [`phylogenetics.py`](src/jax_genetics/computational_genomics/phylogenetics.py) | Infer a small tree from synthetic sequence distances. |
| [25 DNA motifs](lessons/04_computational_genomics/25_dna_motifs.py) | [`dna_motifs.py`](src/jax_genetics/computational_genomics/dna_motifs.py) | Detect a planted pattern in artificial strings. |
| [26 Gene expression](lessons/04_computational_genomics/26_gene_expression.py) | [`gene_expression.py`](src/jax_genetics/computational_genomics/gene_expression.py) | Predict a simulated expression measurement. |
| [27 Variant effects](lessons/04_computational_genomics/27_variant_effects.py) | [`variant_effects.py`](src/jax_genetics/computational_genomics/variant_effects.py) | Predict a rule-defined effect on artificial sequence pairs. |
| [28 DNA language model](lessons/04_computational_genomics/28_dna_language_model.py) | [`dna_language_model.py`](src/jax_genetics/computational_genomics/dna_language_model.py) | Measure next-symbol prediction on synthetic DNA strings. |
