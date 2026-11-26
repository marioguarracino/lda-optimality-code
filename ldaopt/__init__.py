"""Code for "When is linear discriminant analysis Bayes-optimal? Exact conditions under location shifts"."""
from .diagnostics import energy_shift_test, energy_homogeneity, energy_z, ellipticity_test, residuals
from .logconcave import LogConcaveND
from .pmlb import prepare, candidates
