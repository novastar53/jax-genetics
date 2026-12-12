"""06 SNP genotype data

Theory

A single-nucleotide polymorphism (SNP) is a position in the genome with
nucleotide variation in a population. A biallelic genotype can be stored as the
count of a chosen allele.

Build

Generate a matrix with individuals in rows and independent biallelic markers in
columns. Assign each marker its own allele frequency and encode each genotype
as 0, 1, or 2.

Experiment

Compare each marker's input frequency with its frequency estimated from the
matrix. Repeat with more individuals and plot the estimation errors.

Check your work

Check the matrix shape and valid genotype range. State which assumptions make
the markers independent in this dataset.
"""

num_individuals = 200
num_markers = 50

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
