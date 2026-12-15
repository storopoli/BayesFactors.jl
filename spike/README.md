# Spike

Milestone 2 of `PLAN.md`: checks that Turing chains can be turned into unconstrained draws and log densities for bridge sampling, on three conjugate models with known evidence.

Run from the repository root: `julia --project=spike -e 'using Pkg; Pkg.instantiate()'`, then `julia --project=spike --threads=auto spike/spike.jl`. It prints PASS or FAIL per model and criterion and exits non-zero on any failure.

This directory is deleted in milestone 4.
