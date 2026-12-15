# BayesFactors.jl

BayesFactors.jl estimates a model's marginal likelihood from its posterior draws by bridge sampling, compares models with Bayes factors and posterior model probabilities, and has default Bayesian tests with the same priors as R's BayesFactor package.

## Status

The package is under development. It is not registered and nothing in it is usable yet. [PLAN.md](PLAN.md) lists what is done and what comes next.

## Planned scope

The first release will have three layers.

The evidence layer takes a model and its posterior draws and returns the log marginal likelihood with a numerical standard error. It uses bridge sampling with a normal proposal and works on any model that implements the [LogDensityProblems.jl](https://github.com/tpapp/LogDensityProblems.jl) interface. [Turing.jl](https://turinglang.org) models are supported through a package extension, so the package itself does not depend on Turing.

The comparison layer turns those estimates into Bayes factors and posterior model probabilities, and carries the numerical error through to both. It also computes the Savage-Dickey density ratio for a point null hypothesis.

The default tests are the JZS t-test, a test for a proportion and a test for a correlation. Their priors and default scales follow R's [BayesFactor](https://cran.r-project.org/package=BayesFactor).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this package by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
