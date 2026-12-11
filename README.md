# JAX Genetics

Learn genetic modeling by building one small model per lesson. Read the short theory section, implement the model, change one assumption or parameter, and compare the outcomes. You can start without a genetics background. The exercises assume basic Python and probability.

## Getting started

Install uv and run these commands from the project root. The project selects Python 3.12 via `.python-version`.

```bash
uv sync --locked
uv run pytest
uv run jupyter lab
```

In JupyterLab, select the Python 3 kernel and open [Lesson 1](lessons/01_foundations/01_single_locus_inheritance.ipynb). The starter cells set up inputs. Implement the TODOs, run the experiment, and summarize what your figure or metrics show. Keep the random seed when you want to repeat a run.

Reusable code can go in the matching phase subpackage under `src/jax_genetics/`. The tests check the environment and leave the modeling exercises to you. Save downloaded datasets under `data/` and local outputs under `results/`. Git ignores both directories' contents.

## Course map

### Foundations

| Lesson | Model or experiment |
| --- | --- |
| [01 Single-locus inheritance](lessons/01_foundations/01_single_locus_inheritance.ipynb) | Simulate inheritance at one locus. |
| [02 Mendelian dominance](lessons/01_foundations/02_mendelian_dominance.ipynb) | Map inherited genotypes to observable traits. |
| [03 Hardy–Weinberg](lessons/01_foundations/03_hardy_weinberg.ipynb) | Compare genotype frequencies with a random-mating baseline. |
| [04 Mutation](lessons/01_foundations/04_mutation.ipynb) | Measure substitutions in artificial strings. |
| [05 Recombination and linkage](lessons/01_foundations/05_recombination_linkage.ipynb) | Simulate transmission across two linked loci. |
| [06 SNP genotype data](lessons/01_foundations/06_snp_genotype_data.ipynb) | Generate and summarize a synthetic genotype matrix. |

### Population genetics

| Lesson | Model or experiment |
| --- | --- |
| [07 Drift and Wright–Fisher](lessons/02_population_genetics/07_drift_wright_fisher.ipynb) | Simulate allele-frequency changes in a finite population. |
| [08 Selection](lessons/02_population_genetics/08_selection.ipynb) | Compare a simple selection model with a neutral baseline. |
| [09 Migration and admixture](lessons/02_population_genetics/09_migration_admixture.ipynb) | Model allele exchange between two populations. |
| [10 Bottlenecks](lessons/02_population_genetics/10_bottlenecks.ipynb) | Track diversity through a temporary reduction in population size. |
| [11 Linkage disequilibrium](lessons/02_population_genetics/11_linkage_disequilibrium.ipynb) | Measure nonrandom association between alleles at two loci. |
| [12 Ancestry PCA](lessons/02_population_genetics/12_ancestry_pca.ipynb) | Explore structure in a synthetic genotype matrix. |
| [13 Coalescent](lessons/02_population_genetics/13_coalescent.ipynb) | Simulate ancestry backward in time. |
| [14 Demographic inference](lessons/02_population_genetics/14_demographic_inference.ipynb) | Infer a toy demographic parameter by comparing simulations. |

### Statistical genetics

| Lesson | Model or experiment |
| --- | --- |
| [15 Polygenic traits](lessons/03_statistical_genetics/15_polygenic_traits.ipynb) | Simulate a quantitative trait influenced by many loci. |
| [16 Heritability](lessons/03_statistical_genetics/16_heritability.ipynb) | Estimate the variance fraction attributable to additive genetics. |
| [17 Gene–environment interaction](lessons/03_statistical_genetics/17_gene_environment_interaction.ipynb) | Fit a regression in which an allele's effect varies by environment. |
| [18 GWAS](lessons/03_statistical_genetics/18_gwas.ipynb) | Scan markers for association with a synthetic trait. |
| [19 Population stratification](lessons/03_statistical_genetics/19_population_stratification.ipynb) | Test how population structure can confound association scans. |
| [20 Polygenic risk scores](lessons/03_statistical_genetics/20_polygenic_risk_scores.ipynb) | Evaluate an additive score on a fictional binary outcome. |
| [21 Imputation](lessons/03_statistical_genetics/21_imputation.ipynb) | Recover intentionally hidden genotypes. |

### Computational genomics and ML

| Lesson | Model or experiment |
| --- | --- |
| [22 DNA Markov models](lessons/04_computational_genomics/22_dna_markov_models.ipynb) | Compare sequence models on artificial DNA strings. |
| [23 Sequence alignment](lessons/04_computational_genomics/23_sequence_alignment.ipynb) | Align two short artificial strings. |
| [24 Phylogenetics](lessons/04_computational_genomics/24_phylogenetics.ipynb) | Infer a small tree from synthetic sequence distances. |
| [25 DNA motifs](lessons/04_computational_genomics/25_dna_motifs.ipynb) | Detect a planted pattern in artificial strings. |
| [26 Gene expression](lessons/04_computational_genomics/26_gene_expression.ipynb) | Predict a simulated expression measurement. |
| [27 Variant effects](lessons/04_computational_genomics/27_variant_effects.ipynb) | Predict a rule-defined effect on artificial sequence pairs. |
| [28 DNA language model](lessons/04_computational_genomics/28_dna_language_model.ipynb) | Measure next-symbol prediction on synthetic DNA strings. |
