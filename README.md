# BayesFactors.jl

[![Stable docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://storopoli.github.io/BayesFactors.jl/stable/)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://storopoli.github.io/BayesFactors.jl/dev/)
[![CI](https://github.com/storopoli/BayesFactors.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/storopoli/BayesFactors.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/storopoli/BayesFactors.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/storopoli/BayesFactors.jl)

BayesFactors.jl estimates a model's marginal likelihood from its posterior draws by bridge sampling, compares models with Bayes factors and posterior model probabilities, and has default Bayesian tests with the same priors as R's BayesFactor package.

## Installation

```julia
using Pkg
Pkg.add("BayesFactors")
```

It needs Julia 1.10 or later.

## Comparing two Turing models

`bridgesampling` takes a [Turing.jl](https://turinglang.org) model and the chain sampled from it. It returns an estimate of the log marginal likelihood with a numerical standard error (NSE). Turing support is a package extension, so it is available once both packages are loaded.

```julia
using Turing, BayesFactors, StableRNGs

@model function null(y)
    σ ~ Exponential(1)
    for i in eachindex(y)
        y[i] ~ Normal(0, σ)
    end
end

@model function alt(y)
    μ ~ Normal(0, 1)
    σ ~ Exponential(1)
    for i in eachindex(y)
        y[i] ~ Normal(μ, σ)
    end
end

rng = StableRNG(1)
y = 0.4 .+ randn(rng, 30)
chain0 = sample(rng, null(y), NUTS(), MCMCThreads(), 2_000, 4)
chain1 = sample(rng, alt(y), NUTS(), MCMCThreads(), 2_000, 4)

e0 = bridgesampling(rng, null(y), chain0)
e1 = bridgesampling(rng, alt(y), chain1)
```

```
julia> e1
BridgeEstimate
  log evidence: -42.3407 ± 0.0025 (NSE)
  4000 posterior draws (ESS 3101) in 4 chains, 4000 proposal draws, 2 parameters
  converged in 4 iterations, estimated overlap 0.99
  proposal: full covariance from 4000 draws
```

`bayesfactor` compares two estimates, and `posterior_probabilities` turns any number of them into posterior model probabilities. Both carry the numerical error through.

```
julia> bayesfactor(e1, e0; models = ("alt", "null"))
BayesFactor: alt over null
  log BF: -0.5558 ± 0.0029 (NSE)
  BF:     0.5736 (0.5704 to 0.5769, 95% numerical error)

julia> posterior_probabilities((; alt = e1, null = e0))
ModelProbabilities (uniform prior)
  alt:  0.36453 ± 0.00067 (NSE)
  null: 0.63547 ± 0.00067 (NSE)
```

A Bayes factor of 0.57 for `alt` over `null` means these data are about 1.7 times as probable under the null model, which fixes the mean at 0, as under the alternative. The interval after the Bayes factor is the Monte Carlo error of the estimate. It does not account for the choice of priors.

## Other models

`bridgesampling(ℓ, draws)` works without Turing. `ℓ` is any object that implements the [LogDensityProblems.jl](https://github.com/tpapp/LogDensityProblems.jl) interface for the unnormalised log posterior on the unconstrained scale, and `draws` is an array of posterior draws on that scale. The documentation has a worked example.

## Checking an estimate

Every estimate comes with diagnostics: the overlap between the proposal and the posterior, the share of the estimate carried by its largest term, the agreement between chains, and R-hat. A warning is printed when one of them crosses its threshold, and the `flags` field of the result lists the ones that fired. The documentation says what each one means and which failures none of them can detect.

## Savage-Dickey density ratio

When the null model is a larger model with one parameter fixed at a value, and the prior of the other parameters under the null model is their prior under the larger model conditional on that parameter being at the value, the Bayes factor for the larger model is the prior density of that parameter at the value divided by its posterior density there. `savagedickey` estimates it from the posterior draws of the larger model:

```
julia> savagedickey(Array(chain1[@varname(μ)]), Normal(0, 1), 0.0)
SavageDickeyEstimate: alternative over null (θ₀ = 0.0)
  log BF: -0.537 ± 0.05 (NSE)
  BF:     0.584 (0.53 to 0.644, 95% numerical error)
  log prior density at θ₀:     -0.9189385332 (exact)
  log posterior density at θ₀: -0.382 ± 0.05 (NSE)
  posterior: 8000 draws in 4 chains, unbounded scale, bandwidth 0.0249
    480 effective draws under the kernel, log density at h/2 minus at 2h: -0.037
```

This agrees with the bridge sampling result above, with a larger numerical error.

## Default tests

`ttestbf`, `proportionbf` and `correlationbf` are default Bayesian tests for a mean or a difference between two means, a proportion, and a correlation. Their priors and default scales follow R's [BayesFactor](https://cran.r-project.org/package=BayesFactor), and the test suite checks them against it.

```
julia> ttestbf(y)
BayesFactor: alternative over null (JZS t-test, one-sample, rscale = 0.7071)
  log BF: -0.463809
  BF:     0.628884
  deterministic error: 1.0e-13 (log scale)

julia> proportionbf(62, 100)
BayesFactor: alternative over null (proportion test, rscale = 0.5, p0 = 0.5)
  log BF: 1.3053
  BF:     3.68878
  deterministic error: 2.0e-13 (log scale)

julia> correlationbf(; r = 0.35, n = 50)
BayesFactor: alternative over null (correlation test, rscale = 0.3333)
  log BF: 1.654
  BF:     5.22783
  deterministic error: 8.9e-14 (log scale)
```

These results have no Monte Carlo error, because each is a one-dimensional integral computed by quadrature. `ttestbf` and `correlationbf` also accept summary statistics in place of the data.

## Documentation

The [documentation](https://storopoli.github.io/BayesFactors.jl/stable/) covers the method, the diagnostics and the full API.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this package by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
