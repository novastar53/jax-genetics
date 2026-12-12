"""20 Polygenic risk scores

Theory

A polygenic score combines genotype counts using estimated marker weights. Its
performance can change when the target population differs from the training
population.

Build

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

training_size = 1_000
evaluation_size = 500

# TODO: Build the model described above.

# TODO: Run the comparison and record your observations.
