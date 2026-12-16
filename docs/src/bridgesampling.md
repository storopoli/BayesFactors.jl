# Bridge sampling

[`bridgesampling`](@ref) estimates the log evidence

```math
\log p(y) = \log \int p(y \mid \theta)\, p(\theta)\, d\theta
```

of one model from two inputs: draws from the posterior ``p(\theta \mid y)``, and a function
that evaluates the unnormalised log posterior ``\log q(\theta) = \log p(y \mid \theta) +
\log p(\theta)`` at any parameter value. It fits a multivariate normal proposal ``g`` to
the draws, draws from ``g``, and combines the two sets of draws with the iterative
estimator of [MengWong1996](@citet). The [Method](method.md) page gives the formulas.

## What the log density must be

`ℓ` is any object that implements the
[LogDensityProblems](https://github.com/tpapp/LogDensityProblems.jl) interface:
`LogDensityProblems.capabilities` must not return `nothing`, and
`LogDensityProblems.dimension(ℓ)` must equal the number of parameters in the draws.
`bridgesampling` evaluates `LogDensityProblems.logdensity(ℓ, θ)` and never asks for a
gradient, so `LogDensityOrder{0}()` is enough.

The value of `logdensity(ℓ, θ)` must be a log density with respect to Lebesgue measure on
the scale of the draws, and its integral over that scale must be the evidence.

The draws and the log density must use the same parametrisation. If a positive parameter
``\sigma`` is sampled as ``\phi = \log \sigma``, then the log density is a function of
``\phi`` and includes the log-Jacobian ``\log |d\sigma / d\phi| = \phi``. Without it, the
function no longer integrates to ``p(y)``.

The scale should be unconstrained. The proposal is normal on all of ``\mathbb{R}^d``, and
it matches the posterior best where the posterior is closest to normal, which is rarely on
a bounded scale. The estimate stays valid on a bounded scale, provided the log density
returns `-Inf` outside the support (a proposal draw with log density `-Inf` contributes
nothing), but it is less precise: for the beta-binomial model below, the NSE on the
probability scale was about twice the NSE on the logit scale. If every proposal draw has
log density `-Inf`, the estimate fails.

Every normalising constant of the prior and of the likelihood must be included: the
binomial coefficient, ``-\tfrac{n}{2}\log 2\pi`` of a normal likelihood, ``-\log
B(a, b)`` of a beta prior, and so on. LogDensityProblems allows a log density to be off by
an additive constant, because samplers do not need the constant. Here the constant goes
straight into the log evidence: a log density that is too large by ``c`` gives a log
evidence that is too large by ``c``, and a Bayes factor against another model is then off by
``c`` as well. No diagnostic can detect this. The example below shows it. An improper prior
has no normalising constant at all, so its log evidence is not defined.

## The draws

`draws` is an array of size `(draws, chains, parameters)`, or a matrix of size
`(draws, parameters)` for a single chain. The estimator treats them as stationary, equally
weighted draws from the posterior of exactly the model and data that `ℓ` describes. Draws
from another model, from a tempered or weighted sampler, or from chains that have not
converged give a wrong estimate whose NSE does not show it.

With a fitted proposal, the default, the first half of every chain fits the proposal and
the second half goes into the estimator (`split = true`). Each chain needs at least 10
draws in the estimator, so at least 19 draws per chain with `split = true`. A parameter
that is constant over the draws (or over the draws in the estimator, or over the fitting
draws) is an error, and so is a draw that is not finite.

## A worked example

A beta-binomial model has ``y = 7`` successes in ``n = 20`` trials, with ``p \sim
\mathrm{Beta}(2, 3)``. Its evidence is the beta-binomial probability of ``y``, and the
posterior is ``\mathrm{Beta}(9, 16)``. On the logit scale, ``\theta = \log(p / (1 - p))``,
the log-Jacobian is ``\log |dp / d\theta| = \log p + \log(1 - p)``.

```@example bridge
using BayesFactors, Distributions, LogDensityProblems, StableRNGs

struct BetaBinomialModel
    y::Int
    n::Int
    a::Float64
    b::Float64
end

LogDensityProblems.capabilities(::Type{BetaBinomialModel}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.dimension(::BetaBinomialModel) = 1

function LogDensityProblems.logdensity(m::BetaBinomialModel, θ)
    p = 1 / (1 + exp(-θ[1]))                    # inverse logit
    return logpdf(Binomial(m.n, p), m.y) +      # likelihood, with the binomial coefficient
           logpdf(Beta(m.a, m.b), p) +          # prior, with 1 / B(a, b)
           log(p) + log1p(-p)                   # log-Jacobian of the logit transform
end

model = BetaBinomialModel(7, 20, 2.0, 3.0)
exact = logpdf(BetaBinomial(20, 2.0, 3.0), 7)
```

The posterior draws come from the exact posterior here, four chains of 2000, mapped to the
logit scale. With a sampler they would be the sampler's draws, on the same scale.

```@example bridge
rng = StableRNG(1)
p = rand(rng, Beta(9, 16), 2_000, 4)
draws = reshape(log.(p) .- log1p.(-p), 2_000, 4, 1)
e = bridgesampling(rng, model, draws)
```

```@example bridge
(estimate = logevidence(e), exact, error = logevidence(e) - exact, nse = nse(e))
```

The error is of the size of the NSE, as it should be for an estimate whose only error is
Monte Carlo error.

## Reading the result

The result is a [`BridgeEstimate`](@ref). Its printed form has up to five lines:

- the log evidence and its NSE, the log evidence rounded at the decade of the NSE's
  second significant digit;
- the number of posterior draws that went into the estimator, their effective number (ESS)
  used for the weights, the number of chains, of proposal draws and of parameters;
- whether the iteration converged and in how many steps, and the estimated overlap between
  posterior and proposal, an estimate of a quantity that is at most 1;
- the covariance the proposal used and the number of draws it was fitted to;
- `flags:` followed by the diagnostics that fired, present only when one did.

[`logevidence`](@ref) and [`nse`](@ref) give the two numbers. Every diagnostic is a field
of the result, and `e.flags` lists those that fired, whether or not a warning was printed.
The [Diagnostics](diagnostics.md) page describes each one.

```@example bridge
(e.ess, e.s1, e.overlap, e.max_weight_share, e.rhat_max, e.flags)
```

The NSE is the estimated standard deviation of the log evidence over repeated runs with
new draws. It is on the log scale, so an NSE of 0.01 means a relative error of about 1% in
the evidence. It covers Monte Carlo error only; [Comparing models](comparison.md) says
what that leaves out.

## A dropped constant

Writing the binomial likelihood without its coefficient, ``y \log p + (n - y)\log(1 -
p)``, is enough for a sampler. For the evidence it is not:

```@example bridge
struct KernelOnly
    m::BetaBinomialModel
end

LogDensityProblems.capabilities(::Type{KernelOnly}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.dimension(::KernelOnly) = 1

function LogDensityProblems.logdensity(k::KernelOnly, θ)
    (; y, n, a, b) = k.m
    p = 1 / (1 + exp(-θ[1]))
    return y * log(p) + (n - y) * log1p(-p) + logpdf(Beta(a, b), p) + log(p) + log1p(-p)
end

full = bridgesampling(StableRNG(2), model, draws)
kernel = bridgesampling(StableRNG(2), KernelOnly(model), draws)
(difference = logevidence(full) - logevidence(kernel), constant = log(binomial(20, 7)),
 nse_full = nse(full), nse_kernel = nse(kernel), flags = kernel.flags)
```

Both runs use the same proposal draws, so the two estimates differ by exactly the missing
constant, ``\log \binom{20}{7} = \log 77520 \approx 11.26``. The kernel-only estimate has
the same NSE and no flag; nothing in the result shows that its log evidence is wrong.

## Keywords

| Keyword | Default | Meaning |
|:--------|:--------|:--------|
| `proposal` | `NormalProposal()` | the proposal; see below |
| `split` | `true` | with a fitted proposal, fit it to the first half of each chain and use the second half in the estimator; `false` uses every draw for both |
| `nproposal` | `nothing` | the number of proposal draws ``N_2``; `nothing` means as many as there are posterior draws in the estimator |
| `ess` | `true` | weight the posterior draws by their effective number in ``s_1``; `false` uses their number |
| `tol` | `1e-10` | stop the iteration when the log of the estimate changes by less than this; finite and ≥ 0 |
| `maxiter` | `1000` | iterations before the switch to bisection |
| `logdensities` | `nothing` | precomputed `logdensity(ℓ, θ)` at every posterior draw |
| `warn` | `true` | print a warning for each diagnostic that fires |
| `overlap_limit` | `0.01` | threshold of the `:overlap` flag |
| `weight_share_limit` | `0.2` | threshold of the `:weight_share` flag |
| `chain_discrepancy_limit` | `4.0` | threshold of the `:chain_discrepancy` flag |
| `rhat_limit` | `1.05` | threshold of the `:rhat` flag |
| `nse_limit` | `0.1` | threshold of the `:nse` flag |

The thresholds must be finite and ≥ 0.

An optional random number generator comes first, `bridgesampling(rng, ℓ, draws)`; it draws
the proposal draws. With a `StableRNG` the result is reproducible.

`split = false` reuses the draws that fitted the proposal in the estimator. The estimate
is still consistent, but the NSE does not account for that reuse.

A larger `nproposal` lowers the part of the NSE that comes from the proposal draws, at the
cost of one log density evaluation per draw. It also lowers the weight ``s_1``, which
changes the bridge terms at the posterior draws and so their part of the NSE.

`logdensities` saves the evaluation of `ℓ` at the posterior draws when the values are
already known. It has size `(draws, chains)`, or is a vector for a matrix of draws, and
must hold the same function as `ℓ`, on the same scale. A log density stored by a sampler
on the constrained scale lacks the log-Jacobian and does not qualify. `ℓ` is still
evaluated at the proposal draws.

## The proposal

The `proposal` keyword takes an [`AbstractProposal`](@ref). In this version the only
subtype is [`NormalProposal`](@ref), and the interface for defining another is not public.

`NormalProposal()` is fitted to the fitting draws: their mean, and their covariance through
a Cholesky factor of their correlation matrix. When that matrix is too badly conditioned
(condition number above `condlimit`, default `1e12`) or has no Cholesky factor, a ridge
is added to it; with no more fitting draws than parameters, only the variances are used.
Either fallback fires the `:proposal` flag. `NormalProposal(; condlimit = 1e10)` changes
the limit.

`NormalProposal(μ, Σ)` is a fixed proposal with mean `μ` and covariance `Σ`. It ignores
`split`: every draw goes into the estimator. The proposal used is stored in `e.proposal`,
and `mean(e.proposal)` and `cov(e.proposal)` return its moments.

```@example bridge
using Statistics
mean(e.proposal), cov(e.proposal)
```
