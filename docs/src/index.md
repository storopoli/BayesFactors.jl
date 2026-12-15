# BayesFactors.jl

```@docs
BayesFactors
```

BayesFactors.jl estimates the marginal likelihood (the evidence) ``p(y \mid M)`` of a
Bayesian model from posterior draws, and turns evidences into Bayes factors and posterior
model probabilities. It has five parts:

- [`bridgesampling`](@ref) estimates the log evidence from posterior draws and the
  unnormalised log posterior, with a numerical standard error (NSE) and diagnostics.
  It accepts any log density that implements the
  [LogDensityProblems](https://github.com/tpapp/LogDensityProblems.jl) interface, and, with
  Turing loaded, a Turing model and the chain sampled from it.
- [`bayesfactor`](@ref) and [`posterior_probabilities`](@ref) compare models through their
  evidences and carry the Monte Carlo error along.
- [`savagedickey`](@ref) estimates the Bayes factor for a point null inside a model from
  the posterior draws of one parameter, without a second model.
- [`ttestbf`](@ref), [`proportionbf`](@ref) and [`correlationbf`](@ref) are the default
  Bayesian t-test, proportion test and correlation test, computed by quadrature.
- [`LogEvidence`](@ref) holds a log evidence obtained elsewhere, analytic or from another
  estimator, so that it can enter the same comparisons.

Evidences and Bayes factors are carried on the natural log scale, with their errors. A
Bayes factor is the evidence for the first model over the second, or for the alternative
over the null.

## Installation

The package is not yet in the General registry. Install it from GitHub, with Julia 1.10
or later:

```julia
using Pkg
Pkg.add(url = "https://github.com/storopoli/BayesFactors.jl")
```

The Turing support is a package extension. It loads when Turing (more precisely, DynamicPPL
and FlexiChains) is loaded in the same session as BayesFactors, and is tested with Turing
0.49.

## A short tour

A target whose normalising constant is known: the unnormalised density ``q(\theta) =
\exp(-\theta^2/2)`` integrates to ``\sqrt{2\pi}``, so its log evidence is
``\log\sqrt{2\pi} \approx 0.9189``.
[`bridgesampling`](@ref) needs the log density as a LogDensityProblems object and an array
of posterior draws, here four chains of independent normal draws.

```@example tour
using BayesFactors, LogDensityProblems, StableRNGs

struct HalfSquare end
LogDensityProblems.capabilities(::Type{HalfSquare}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.dimension(::HalfSquare) = 1
LogDensityProblems.logdensity(::HalfSquare, θ) = -θ[1]^2 / 2

rng = StableRNG(1)
draws = randn(rng, 1_000, 4, 1)   # (draws, chains, parameters)
e = bridgesampling(rng, HalfSquare(), draws)
```

```@example tour
logevidence(e) - log(sqrt(2π)), nse(e)
```

Evidences from any source combine into a Bayes factor and into posterior model
probabilities:

```@example tour
bayesfactor(e, LogEvidence(0.5); models = ("bridge", "fixed"))
```

```@example tour
posterior_probabilities((; bridge = e, fixed = LogEvidence(0.5)))
```

The default tests need no sampling. A one-sample t-test on 30 observations:

```@example tour
y = 0.4 .+ randn(StableRNG(1), 30)
ttestbf(y)
```

## Where to read next

- [Bridge sampling](bridgesampling.md) explains what the log density must contain and how
  to read the result.
- [Turing models](turing.md) applies it to two Turing models.
- [Comparing models](comparison.md) covers Bayes factors, prior model probabilities and
  what the numerical error does not include.
- [Savage-Dickey](savagedickey.md) needs no second model, and
  [Default tests](tests.md) need no sampling.
- [Diagnostics](diagnostics.md) lists every flag, and the failures that no flag detects.
- [Method](method.md) gives the estimators and the formulas, with references.

The source is at <https://github.com/storopoli/BayesFactors.jl>, under the MIT or Apache
2.0 licence.
