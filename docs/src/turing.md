# Turing models

With Turing loaded, `bridgesampling([rng,] model, chain)` takes a Turing model and the chain
that `sample` returned for it. The extension recomputes every draw on DynamicPPL's
unconstrained scale, evaluates the model's log joint there with the log-Jacobian and every
normalising constant of the distributions in the model, and passes both to the method of
[Bridge sampling](bridgesampling.md). The keywords are the same.

The code on this page needs Turing, so it does not run when the manual is built. The
output below was produced by running it with Julia 1.10.14, Turing 0.49.1, DynamicPPL
0.42.14 and FlexiChains 0.6.46, and the package's Turing tests run the same code.

## Two models for one data set

The data are thirty observations with unknown standard deviation. The null model fixes their mean at 0;
the alternative gives the mean a standard normal prior. Both give ``\sigma`` the same
``\mathrm{Exponential}(1)`` prior.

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

With one thread, `MCMCThreads()` warns that the chains run one after the other; the draws
are the same either way.

```julia-repl
julia> e0
BridgeEstimate
  log evidence: -41.7849 ± 0.0015 (NSE)
  4000 posterior draws (ESS 1935) in 4 chains, 4000 proposal draws, 1 parameter
  converged in 4 iterations, estimated overlap 1.0
  proposal: full covariance from 4000 draws

julia> e1
BridgeEstimate
  log evidence: -42.3407 ± 0.0025 (NSE)
  4000 posterior draws (ESS 3101) in 4 chains, 4000 proposal draws, 2 parameters
  converged in 4 iterations, estimated overlap 0.99
  proposal: full covariance from 4000 draws
```

Each chain has 2000 draws after Turing's warm-up. The first 1000 of each fitted the
proposal and the last 1000 went into the estimator, hence 4000 posterior draws. No
diagnostic fired, and both NSEs are below 0.003.

```julia-repl
julia> bayesfactor(e1, e0)
BayesFactor: first over second
  log BF: -0.5558 ± 0.0029 (NSE)
  BF:     0.5736 (0.5704 to 0.5769, 95% numerical error)

julia> posterior_probabilities((; alt = e1, null = e0))
ModelProbabilities (uniform prior)
  alt:  0.36453 ± 0.00067 (NSE)
  null: 0.63547 ± 0.00067 (NSE)
```

`bayesfactor(e1, e0)` is the evidence for the alternative over the null; the keyword
`models = ("alt", "null")` would name them in the printout. The Bayes factor is 0.57: the
data are 1.74 times as probable under the null model as under the alternative. With equal
prior probabilities, the posterior probability of the alternative is 0.36. This is weak
evidence for the null. The data were generated with a mean of 0.4, but their sample mean
is 0.26 with a standard deviation of 0.88 (a t statistic of 1.6). The alternative's
prior puts much of its mass on means far from 0.26, which these data rule out, and its
evidence is the average of the likelihood over that prior. A larger shift or more data
would favour the alternative. The numerical error is small against all of this:
the 95% interval of the Bayes factor from Monte Carlo error is 0.570 to 0.577.

## The same Bayes factor by Savage-Dickey

The null model is the alternative with ``\mu`` fixed at 0, and ``\sigma`` has the same
prior in both, so the Savage-Dickey density ratio of ``\mu`` at 0 is the same Bayes factor
(see [Savage-Dickey](savagedickey.md)). It needs only the draws of ``\mu`` from the
alternative's chain and the prior of ``\mu``:

```julia-repl
julia> savagedickey(Array(chain1[@varname(μ)]), Normal(0, 1), 0.0)
SavageDickeyEstimate: alternative over null (θ₀ = 0.0)
  log BF: -0.537 ± 0.05 (NSE)
  BF:     0.584 (0.53 to 0.644, 95% numerical error)
  log prior density at θ₀:     -0.9189385332 (exact)
  log posterior density at θ₀: -0.382 ± 0.05 (NSE)
  posterior: 8000 draws in 4 chains, unbounded scale, bandwidth 0.0249
    480 effective draws under the kernel, log density changes by -0.037 from h/2 to 2h
```

`chain1[@varname(μ)]` holds the 2000 × 4 draws of ``\mu``, and `Array` turns them into a
`(draws, chains)` matrix. The two estimates of the log Bayes factor, −0.537 ± 0.050 and
−0.556 ± 0.003, differ by 0.019, less than half of their combined NSE. The Savage-Dickey
NSE is 17 times that of the bridge sampling estimate: the kernel estimate of the posterior
density at 0 rests on the draws near 0, about 480 effective draws out of 8000, while bridge
sampling uses all of them. The smoothing diagnostic (a change of −0.037 between half and
twice the bandwidth) suggests a smoothing bias of about 0.01, below the NSE.

## What the extension checks

The chain must be the type that Turing's `sample` returns by default, a FlexiChains chain
keyed by `VarName` (FlexiChains 0.6 or 0.7). Draws are read by position, so a thinned
chain, or one whose iterations or chains have been relabelled, gives the same evidence.

The model must be the model that was sampled, with the same data. Conditioned variables
and data arguments are observations. Variables fixed with `fix` are constants with no
prior term. Quantities defined with `:=` are not parameters and are ignored.

An `ArgumentError` is thrown when:

- the chain is of another type, such as an `MCMCChains.Chains` from
  `sample(...; chain_type = MCMCChains.Chains)`;
- the model has a discrete latent variable;
- the model is marked with `setthreadsafe`;
- a variable of the model has no value in the chain, the chain has a variable that the model
  does not have, or the chain stores `missing` for a parameter;
- the log joint recomputed from the model differs from the `logjoint` stored in the chain
  at any draw, with relative tolerance `1e-8` (different data, or a different model, give
  this error);
- the model has other variables at some draw, or at some proposal draw, than at the first
  draw of the chain;
- the log density evaluated from the unconstrained draws does not reproduce the values
  recorded while reading the chain, at 10 draws spread over the chains, as happens for a
  model that calls `rand` outside a tilde statement.

The extension runs the model once per posterior draw and once per proposal draw, and 10
more times for the last check.

## Limits

Only FlexiChains chains are accepted. A chain sampled with
`chain_type = MCMCChains.Chains` has to be sampled again without that keyword, or
converted by hand into an array of unconstrained draws for the core method.

Discrete latent variables are rejected, because bridge sampling needs every parameter to
be continuous. Sum them out of the model, or condition on them.

Thread-safe models (`setthreadsafe(model, true)`) are rejected. A log likelihood computed in
parallel can be added with `@addlogprob!` outside the threaded loop, and the model passed
with `setthreadsafe(model, false)`.

Models whose set of variables depends on the parameter values, such as
`if a > 0; b ~ Normal(); end`, are rejected when the change shows at a posterior draw or a
proposal draw. A model whose variables stay the same but whose supports change with a
parameter value is not detected.

Terms added with `@addlogprob!` enter the log density as written. If such a term leaves
out a normalising constant, the log evidence is off by that constant, and nothing detects
it.

A `Binomial(n, p)` with a beta-distributed `p` can make NUTS throw a `DomainError` when the
linked `p` rounds to 1.0 during automatic differentiation. `Binomial(n, p; check_args =
false)` avoids it and leaves the density unchanged.
