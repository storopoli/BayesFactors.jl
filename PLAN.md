# Plan for v0.1.0

This file tracks the work up to the first release. Each pull request updates it, and the
last pull request before the release deletes it.

Nothing below has been run in Julia yet unless a milestone is ticked. Statements about other
packages are marked **[R]** when read from source at the named tag (file and line given),
**[O]** when observed by running the named versions, and **[A]** when assumed.

## Milestones

One pull request each, in this order.

- [x] 0. Repository: licences, README, AGENTS.md, this file
- [x] 1. Package skeleton: `Project.toml`, module, test environments, Aqua, formatter, CI, docs scaffold
- [x] 2. Spike: chain to unconstrained draws to evidence on three conjugate Turing models (section 4)
- [ ] 3. Evidence layer: proposal, iteration, NSE, diagnostics (section 3)
- [ ] 4. Turing extension and extraction suite (section 4)
- [ ] 5. Comparison layer: `bayesfactor`, `posterior_probabilities`, Savage-Dickey (sections 2, 5)
- [ ] 6. Default tests: t, proportion, correlation, with R fixtures (section 6)
- [ ] 7. Docs and README usage
- [ ] 8. Release: delete this file, check the registration list in section 8

After the release, in other repositories: a companion script and a lecture section for
`storopoli/Bayesian-Statistics`, and a blog post (section 9).

## 1. Scope and dependencies

v0.1.0 contains:

- bridge sampling with a normal proposal, a numerical standard error (NSE) and diagnostics;
- a package extension for Turing models sampled into FlexiChains chains;
- Bayes factors, posterior model probabilities, and the Savage-Dickey density ratio for a
  null value inside the prior's support;
- the JZS t-test (one-sample, paired, two-sample; two-sided), a proportion test and a
  correlation test.

Later: warp-III proposal, Savage-Dickey at a boundary, MCMCChains extension, one-sided and
interval nulls, JZS regression and ANOVA, threaded evaluation, covariance between evidence
estimates.

Hard dependencies: `LinearAlgebra`, `Random`, `Statistics`, Distributions `0.25`,
LogDensityProblems `2`, LogExpFunctions `0.3, 1`, MCMCDiagnosticTools `0.3.15`, QuadGK `2`,
HypergeometricFunctions `0.3`, SpecialFunctions `2`. Each is added in the pull request whose
code first uses it.

- MCMCDiagnosticTools gives `ess` (bridge weights), `mcse` (NSE, Savage-Dickey) and `rhat`.
  Releases before 0.3.15 are not used because 0.3.0 accepts only 3-d arrays **[R: v0.3.0
  src/ess_rhat.jl L260; v0.3.15 L263]**.
- HypergeometricFunctions and SpecialFunctions are for the correlation test only.

Weak dependencies: DynamicPPL `0.42.14` and FlexiChains `0.6, 0.7`, with one extension,
`BayesFactorsFlexiChainsExt = ["DynamicPPL", "FlexiChains"]`.

Julia `1.10`. The extension effectively needs 1.10.8, because DynamicPPL and FlexiChains do
**[R: their Project.toml at v0.42.14, v0.6.46, v0.7.5]**.

There is no MCMCChains extension. Turing 0.49.1 samples into FlexiChains by default and its
MCMCChains compat stops at 7 **[R: Turing v0.49.1 Project.toml, src/mcmc/Inference.jl L61]**.

## 2. Public API

Every comparison returns evidence for the first argument over the second, or the alternative
over the null. `inv` flips it. Errors are carried on the log scale.

### Evidence

```julia
bridgesampling([rng,] ℓ, draws; proposal = NormalProposal(), split = true,
               nproposal = nothing, ess = true, tol = 1e-10, maxiter = 1_000,
               logdensities = nothing, warn = true) -> BridgeEstimate
bridgesampling([rng,] model::DynamicPPL.Model, chain; kwargs...)   # extension
logevidence(e)
nse(e)
LogEvidence(value, nse = 0.0)   # analytic values or other estimators
```

- `ℓ` implements `LogDensityProblems.logdensity` and `dimension` **[A]**. It is the
  unnormalised log posterior on the unconstrained scale, log-Jacobian included.
- `draws` is `(draws, chains, parameters)`, or a matrix `(draws, parameters)` for one chain
  **[R: MCMCDiagnosticTools v0.3.20 src/ess_rhat.jl L226-227]**.
- Contract, stated in the docstring: the draws are stationary, equally weighted draws from
  the posterior of exactly this model and data.
- `BridgeEstimate <: AbstractEvidence` holds `logevidence`, `nse`, `converged`, `iterations`,
  `ndraws`, `nproposal`, `ess`, `overlap`, `chain_logevidence`, `max_weight_share`,
  `rhat_max`, the fitted proposal, and the log ratios `l1`, `l2`.
- A failed estimate has `logevidence = NaN` and `bayesfactor` refuses it.

```
BridgeEstimate
  log evidence: -146.2931 ± 0.0042 (NSE)
  4000 posterior draws (ESS 3120) in 4 chains, 4000 proposal draws, 5 parameters
  converged in 9 iterations, estimated overlap 0.87
```

### Comparison

```julia
bayesfactor(e1, e2) -> BayesFactor          # logbf(bf), nse(bf), inv(bf)
posterior_probabilities(es::NamedTuple; prior = nothing) -> ModelProbabilities
savagedickey(draws, prior::UnivariateDistribution, θ0;
             support = extrema(prior), bandwidth = :silverman) -> BayesFactor
savagedickey(draws, prior_draws::AbstractVector, θ0; support, bandwidth)
```

Both propagation formulas assume independent evidence estimates, which holds when each comes
from its own chains and its own proposal draws. The docstrings say so.

- Bayes factor: `log BF₁₂ = ℓ̂₁ − ℓ̂₂` with `nse = √(nse₁² + nse₂²)`. `show` prints the log
  Bayes factor ± NSE and the Bayes factor with the interval `exp(log BF ± 1.96·nse)`,
  labelled as numerical error. Beyond the `Float64` range it prints a power of ten.
- Model probabilities: `pₖ = softmax(ℓ̂ₖ + log πₖ)` with the first-order delta method,
  `Var(pₖ) = pₖ² [(1 − pₖ)² nseₖ² + Σ_{j≠k} pⱼ² nseⱼ²]`. A warning fires when any NSE exceeds
  0.5.
- `BayesFactor` keeps Monte Carlo error in `nse` and quadrature error in `abserr`.

```
BayesFactor: alt over null
  log BF: 3.214 ± 0.006 (NSE)
  BF:     24.9  (24.6 to 25.2)
```

### Default tests

```julia
ttestbf(x; μ0 = 0, rscale = √2/2)                # one-sample
ttestbf(x, y; paired = false, rscale = √2/2)     # two-sample (pooled variance) or paired
ttestbf(; t, n1, n2 = 0, rscale = √2/2)          # from summary statistics
proportionbf(y, n; p0 = 0.5, rscale = 1/2)
correlationbf(x, y; rscale = 1/3)
```

Each returns a `BayesFactor` (alternative over null) with `nse = 0`, `abserr` from the
quadrature (0 for a closed form), and a label naming the test and scale.

### End-to-end example for the README

```julia
using Turing, BayesFactors, StableRNGs

@model function null(y)
    σ ~ Exponential(1)
    for i in eachindex(y); y[i] ~ Normal(0, σ); end
end
@model function alt(y)
    μ ~ Normal(0, 1)
    σ ~ Exponential(1)
    for i in eachindex(y); y[i] ~ Normal(μ, σ); end
end

rng = StableRNG(1)
y = 0.4 .+ randn(rng, 30)
chain0 = sample(rng, null(y), NUTS(), MCMCThreads(), 2_000, 4)
chain1 = sample(rng, alt(y),  NUTS(), MCMCThreads(), 2_000, 4)

e0 = bridgesampling(rng, null(y), chain0)
e1 = bridgesampling(rng, alt(y),  chain1)
bayesfactor(e1, e0)
posterior_probabilities((; alt = e1, null = e0))
```

## 3. Bridge sampling

From Meng and Wong (1996), Gronau et al. (2017) and Frühwirth-Schnatter (2004). Notation:
`q` unnormalised posterior, `g` proposal density, `l = log q − log g`.

1. **Split.** The first half of every chain fits the proposal; the second half of every chain
   goes into the estimator. Tests also use independent fitting and evaluation draws, because
   adjacent halves of a short chain are still dependent.
2. **Proposal.** Multivariate normal with the mean and covariance of the fitting half,
   through a Cholesky factor; sampling and log density written by hand. Checked first: more
   fitting draws than parameters, no parameter with zero variance, condition number below a
   stated limit. A failed check adds a ridge scaled by the mean variance, then falls back to
   the diagonal, and the result records which was used. A constant parameter is an error.
3. **Sizes and weights.** `N₂ = N₁` proposal draws by default. `s₁ = N₁ₑ/(N₁ₑ + N₂)`, with
   `N₁ₑ` the median over parameters of `ess(...; kind = :basic)`, capped at `N₁`. This is a
   heuristic for correlated draws; the estimator is consistent for any `s₁`. `ess = false`
   uses `N₁`. At least 20 draws per chain are required, below which the ESS is `NaN` **[R:
   MCMCDiagnosticTools v0.3.20 src/ess_rhat.jl L469-480]**.
4. **Iteration, in log space.** With `l* = median(l₁)` and `ρ = log r`:
   - `log num = logsumexp_j[(l₂ⱼ − l*) − logaddexp(log s₁ + l₂ⱼ − l*, log s₂ + ρ)] − log N₂`
   - `log den = logsumexp_i[−logaddexp(log s₁ + l₁ᵢ − l*, log s₂ + ρ)] − log N₁`
   - `ρ ← F(ρ) = log num − log den`, starting from `ρ = 0`; `log p̂(y) = ρ + l*`.
5. **Stopping rule.** Stop when `|Δρ| < tol`. At `maxiter`, switch to bisection on
   `F(ρ) − ρ`. Every term's log-derivative in `ρ` lies in (−1, 0), so `F′` lies in (−1, 1)
   and `F(ρ) − ρ` is strictly decreasing with one root. A test forces the fallback with
   `maxiter = 3` and requires the same answer.
6. **Non-finite and degenerate inputs.**
   - `-Inf` at a proposal draw is valid and contributes zero.
   - `NaN` or `+Inf` anywhere, or `-Inf` at a posterior draw, is an error with the count.
   - All proposal draws at `-Inf` is a failed estimate.
   - Constant bridge terms give a variance term of exactly 0, decided before any ESS call.
7. **NSE.** With `p̂ = q/p̂(y)`, `f₁ = p̂/(s₁p̂ + s₂g)` at proposal draws and
   `f₂ = g/(s₁p̂ + s₂g)` at posterior draws,
   `RE² = Var(f₁)/(N₂ mean(f₁)²) + (mcse(f₂; kind = mean)/mean(f₂))²` and `nse = √RE²`.
   `mcse` runs on the `(draws, chains)` matrix of the `f₂` values, with the same `s₁` as the
   iteration. The NSE is validated against the spread over replications (section 7), not
   against another package's error estimate.

Detected, with a warning and a field in the result:

| Failure | How |
|---------|-----|
| Non-convergence | `converged = false` after the bisection fallback |
| Poor overlap | `overlap = mean(f₁)`, an estimate of `∫ p g/(s₁p + s₂g)`. The integral is at most 1; the estimate can exceed 1 and is not clamped |
| A few draws dominating | `max_weight_share`: the largest term's share of each sum |
| Sensitivity to the evaluation subset | Rerun the iteration per chain with the shared proposal draws. It cannot see symmetric separated modes; a regression test documents that |
| Chains that disagree | `rhat_max` over parameters |
| Integer-valued column | Warning in the core; the extension rejects discrete latent variables |
| Large error | `nse > 0.1` |

Thresholds are heuristics, exposed as keywords and documented as heuristics.

Documented only: a mode no chain visited; modes with matching marginal moments; models whose
structure changes between draws **[R: DynamicPPL v0.42.14 src/logdensityfunction.jl
L172-177]**; improper priors; unnormalised terms added with `@addlogprob!`; models fitted to
different or differently transformed data.

## 4. Turing extension and the spike

Read at DynamicPPL v0.42.14 and FlexiChains v0.6.46. Run as written in the spike with Turing
0.49.1, DynamicPPL 0.42.14, FlexiChains 0.6.46 and Julia 1.10.14 **[O]**.

```julia
# layout from the first draw: no prior draw, no use of the global RNG
v0 = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator())
_, v0 = init!!(model, v0, InitFromParams(chain, 1, 1, nothing), LinkAll())
# error here if any distribution in get_priors(v0) is discrete
ldf = LogDensityFunction(model, getlogjoint_internal, v0)

vi0 = OnlyAccsVarInfo(LogPriorAccumulator(), LogJacobianAccumulator(),
                      LogLikelihoodAccumulator(), VectorParamAccumulator(ldf))
for j in 1:nchains, i in 1:niters              # positional, whatever the chain's labels
    _, vi = init!!(model, vi0, InitFromParams(chain, i, j, nothing), LinkAll())
    θ[i, j, :] .= get_vector_params(vi)        # copy: the accumulator reuses its buffer
    lp[i, j]    = getlogjoint_internal(vi)
    # getlogjoint(vi) is compared with the chain's stored logjoint when it has one
end
bridgesampling(rng, ldf, θ; logdensities = lp, kwargs...)
```

| Call | Read at (DynamicPPL v0.42.14 unless stated) |
|------|---------|
| `LogDensityFunction(model, getlogdensity, oavi::OnlyAccsVarInfo)` | `src/logdensityfunction.jl` L359-376 |
| `LogDensityProblems.logdensity(ldf, x)`, `dimension(ldf)` | same file, L529-547, L567-569 |
| `getlogjoint_internal(vi) = logprior + loglikelihood − logjac` | `src/abstract_varinfo.jl` L24-25 |
| `VectorParamAccumulator(ldf)`, `get_vector_params(vi)` | `src/accumulators/vector_params.jl` L19-26, L131-141 |
| `VectorValueAccumulator()`, `get_vector_values` | `src/accumulators/vector_values.jl` L58; `src/onlyaccs.jl` L77-79 |
| `PriorDistributionAccumulator()`, `get_priors(vi)` | `src/accumulators/priors.jl` L1-18 |
| `OnlyAccsVarInfo(accs...)` | `src/onlyaccs.jl` L23-25 |
| `init!!(model, vi, init_strategy, transform_strategy)` | `src/model.jl` L816-823 |
| `LinkAll()`, `requires_threadsafe` | `src/transformed_values.jl` L188-189; export list |
| Exports | `src/DynamicPPL.jl` L90-176 |
| Chains store `logjoint` by default | `src/chains.jl` L77-90 |
| `InitFromParams(chain, iter, chain_index, fallback)` | FlexiChains v0.6.46 `ext/FlexiChainsDynamicPPLExt.jl` L282-289 |

What the design depends on:

- The fallback must be `nothing`. Then a variable missing from the chain throws `Variable z
  not found in chain and no fallback strategy provided.` The default, `InitFromPrior()`
  (L286), draws it from its prior without a message, and the `LogDensityFunction` gains a
  dimension **[O]**.
- FlexiChains' own `reevaluate` cannot be used. It hard-codes `UnlinkAll()` (L424), so
  `logjoint(model, chain)` gives constrained-space densities without the Jacobian.
- `get_vector_params` returns the accumulator's own buffer and `reset` keeps it
  (`vector_params.jl` L89-92, L140), so each row is copied. Observed: two calls return the
  same object and the second overwrites the first **[O]**.
- The stored `logjoint` gives a partial check that the model and data match the chain.
  Turing stores it under the key `FlexiChains.Extra(:logjoint)` (not exported);
  `chain[Extra(:logjoint)]` and `chain[:logjoint]` return an iterations × chains `DimArray`
  **[O]**. `getlogjoint(vi)` from the loop above equals it exactly; with one data point
  changed, every draw differs **[O]**.
- Discrete latent variables: `values(get_priors(v0))` gives each prior, built at the first
  draw; `d isa Distribution{<:Any,Discrete}` finds a `Poisson` latent **[O]**.
- `LogDensityFunction(model, getlogjoint_internal, LinkAll())` gives the same dimension and
  the same log density at every draw, but evaluates the model once with `InitFromPrior()` and
  the global RNG (`src/logdensityfunction.jl` L377-391). Keep the first-draw construction.
- Every DynamicPPL name in the code above is exported by DynamicPPL 0.42.14. Turing re-exports
  only `InitFromParams` and `LogDensityFunction`. `using DynamicPPL` clashes with `Base.split`
  (`src/DynamicPPL.jl` L81), so the extension imports names explicitly **[O]**.
- Cost: the loop takes about 0.2 s for 8000 draws of a two-parameter model after compilation,
  0.9 s on the first call **[O]**.
- Models that need thread-safe evaluation are rejected in v0.1 with a clear error.

`using Turing, BayesFactors` loads the extension, because Turing 0.49.1 hard-depends on both
packages **[R: Turing v0.49.1 Project.toml]**. Observed with a stand-in package whose extension
has the same two triggers, in an environment whose only other dependency is Turing: the
extension loads, while `using DynamicPPL` and `using FlexiChains` fail ("not found in current
path"); both are reachable as `Turing.DynamicPPL` and `Turing.FlexiChains` **[O]**. So
`test/turing/Project.toml` lists DynamicPPL and FlexiChains as dependencies if the tests name
them.

Turing test models that put a Beta-distributed probability into `Binomial(n, p)` need
`Binomial(n, p; check_args = false)`. Without it NUTS threw a `DomainError` on each of five
seeds: a linked `p` saturates to 1.0 as a ForwardDiff `Dual` with a non-zero partial, for which
`p <= one(p)` is `false`, and the argument check throws. The density is unchanged
**[O: ForwardDiff 1.5.1, Distributions 0.25.136, Bijectors 0.16.6]**.

FlexiChains 0.6 and 0.7:

- 0.6 is what every Turing 0.49 user has. There `VNChain === FlexiChain{AbstractPPL.VarName}`
  **[R: v0.6.46 src/FlexiChains.jl L87]**.
- In 0.7, `VNChain` is `FlexiChain{VarNames.VarName}`, and `InitFromParams(chain, …)` exists
  only for the old key type **[R: v0.7.5 ext L348-355, L384-385]**.
- The extension dispatches on `FlexiChain{<:DynamicPPL.VarName}`. A second method accepts
  the 0.7 `VNChain` only and calls `FlexiChains.downgrade` **[R: v0.7.5 ext L73-88]**. Any
  other chain type is an `ArgumentError`.
- The 0.7 CI job builds an old-key chain with `AbstractMCMC.from_samples`, upgrades it with
  `FlexiChains.upgrade`, asserts that the key type changed, and requires both to give the
  same evidence. If that job fails, compat becomes `FlexiChains = "0.6"`.

### Spike (milestone 2)

`spike/`, deleted in milestone 4. Turing 0.49.1, NUTS, four chains of 2000 draws after
warm-up; a throwaway bridge sampler without NSE and with `s₁ = N₁/(N₁ + N₂)`. Each exact log
evidence agrees with quadrature of likelihood times prior to 2e-14. All criteria pass **[O]**:

| Criterion | Beta-binomial | Gamma-Poisson | Normal, unknown mean and variance |
|-----------|---------------|---------------|-----------------------------------|
| 1. max `\|logdensity(ldf, θ[i, j, :]) − lp[i, j]\|`, every draw, after filling (≤ 1e-8) | 8.0e-15 | 0 | 0 |
| 2. `\|log p̂(y) − exact\|` (≤ 0.05) | 0.0011 | 0.00042 | 0.0038 |
| 3. distinct rows = distinct chain draws; max relative error of the inverse link | 6757; 1.1e-16 | 7039; 0 | 7064; 0 |
| 4. variable absent from the chain throws | yes | | |
| 5. max `\|getlogjoint(vi) − stored\|`; draws that differ after changing one data point | 0; 100% | 0; 100% | 0; 100% |

Criterion 4 was run on the Beta-binomial with an added `z ~ Normal(0, 1)`. The fallbacks F1
(`to_vector_params(get_vector_values(vi), ldf)`) and F2 (`InitFromParams` on
`FlexiChains.parameters_at(chain; iter = i, chain = j)`) were not needed and not run.

Registry name: AutoMerge is now a package of its own. With AutoMerge 2.0.0,
`meets_name_match_check` and `meets_distance_check` pass for `BayesFactors` against General
(registry tree `ab0d30c9`) **[O]**.

### Extraction suite (milestone 4)

Known draws, no sampler: variables stored elementwise and as a vector; a simplex; a prefixed
submodel; a `:=` quantity; conditioned and fixed variables; a stored `missing`; a thinned and
relabelled chain; a discrete latent variable (rejected); a model needing thread-safe
evaluation (rejected).

## 5. Savage-Dickey

`BF₁₀ = p(θ₀ | M₁) / p(θ₀ | y, M₁)`.

- Domain: a continuous prior and a null value strictly inside the support, where the prior
  density is finite and positive. A null on a boundary is an error that points to bridge
  sampling two models.
- Prior: a `UnivariateDistribution`, so the prior density is exact. A vector of prior draws
  is accepted for derived quantities; then both log densities are estimated and their errors
  combine in quadrature.
- Posterior density at one point: Gaussian kernel on the unconstrained scale (`log(θ − lo)`,
  `log(hi − θ)` or logit for bounded support), times the Jacobian at `θ₀`. Bandwidth
  `h = 0.9·min(sd, IQR/1.34)·n^(−1/5)`; zero is an error. The kernel sum uses `logsumexp`.
- NSE: `mcse(k)/mean(k)` with `kᵢ` the kernel values. It covers Monte Carlo error only.
- Smoothing bias is reported separately: the change in `log f̂` between `h/2` and `2h`, and
  the Kish effective number of draws under the kernel.
- Validity, in the docstring: the same likelihood under the restriction; the nuisance prior
  under M₁ given `θ₀` equal to the prior under M₀; densities finite and positive at `θ₀`.

## 6. Default tests

Default scales follow R's BayesFactor: √2/2 for the t-tests, 1/2 for the proportion test,
1/3 for the correlation test.

| Test | Prior | Bayes factor |
|------|-------|--------------|
| t | δ ~ Cauchy(0, r), as g ~ InvGamma(½, ½) | Rouder et al. (2009) eq. 1, inverted and with scale r: `∫₀^∞ (1 + N g r²)^(−½) [1 + t²/((1 + N g r²)ν)]^(−(ν+1)/2) (2π)^(−½) g^(−3/2) e^(−1/(2g)) dg ÷ (1 + t²/ν)^(−(ν+1)/2)` |
| proportion | logit(p) ~ Logistic(logit p₀, r) | `∫ Binomial(y; n, logistic(λ)) Logistic(λ; logit p₀, r) dλ ÷ Binomial(y; n, p₀)` |
| correlation | ρ ~ stretched Beta(1/κ, 1/κ) on (−1, 1) | Ly et al. (2016) eq. 27: `2^(1−2/κ) √π / B(1/κ, 1/κ) · Γ((n + 2/κ − 1)/2) / Γ((n + 2/κ)/2) · ₂F₁((n−1)/2, (n−1)/2; (n + 2/κ)/2; r²)` |

`N = n`, `ν = n − 1` one-sample or paired; `N = n₁n₂/(n₁ + n₂)`, `ν = n₁ + n₂ − 2` two-sample.

Numerics:

- t-test: integrate over `log g`, with the Jacobian term, and give `quadgk` a breakpoint at
  the integrand's mode. Centre the log integrand on its maximum before exponentiating.
  `abserr` on the log scale is error/value.
- Proportion: log-logistic probabilities throughout; `y = 0` and `y = n` are test cases.
- Correlation: log-gamma and log-beta from SpecialFunctions, never a raw gamma ratio, which
  overflows at n = 500; `_₂F₁` from HypergeometricFunctions **[R: v0.3.31, exported at
  L5]**. `|r| = 1` needs a stated policy.

R calls for the fixtures (BayesFactor 0.9.12-4.8 on CRAN):

- `ttestBF(x = x, mu = 0, rscale = r)`, `ttestBF(x = x, y = y, paired = TRUE, rscale = r)`,
  `ttestBF(x = x, y = y, rscale = r)`, `proportionBF(y, N, p, rscale = r)` and
  `correlationBF(y, x, rscale = r)`: values through `extractBF(bf, logbf = TRUE)`.
- `ttest.tstat(t, n1, n2, rscale = r, simple = FALSE)` for a grid. It returns a list with
  `bf` (log scale), `properror` and `method`, read directly.
- R's correlation series stops at 2000 terms and returns `NA` when it has not converged, for
  example at n = 500, r = 0.95. The generator records those as failures. Over that range the
  reference is a direct `BigFloat` summation of the series.

## 7. Testing

Analytic evidence:

- A multivariate t₅ and a skew target with known normalising constants, in 1, 5 and 20
  dimensions, sampled iid, with a fitted proposal and with a fixed, deliberately mismatched
  normal proposal.
- Conjugate models: normal-normal, Beta-binomial, Gamma-Poisson, normal-inverse-gamma
  regression; in the core with hand-written transforms, and in the extension as Turing
  models.
- Invariance: adding ±1000 to the log density shifts the log evidence by exactly that and
  leaves every diagnostic unchanged. Unequal `N₁` and `N₂`, and ESS weights far from ½.
- Failure targets, each chosen to trigger one diagnostic: no overlap; a two-mode mixture with
  one chain per mode, asymmetric (detected) and symmetric (documented as undetected); a
  forced bisection fallback; a constant parameter.

Tolerances:

- Every stochastic test uses `StableRNG`. No hard-coded stochastic values.
- Accuracy: `|estimate − exact| ≤ 5·nse + 0.01`, and `nse` below a cap set per case.
- NSE calibration, over 200 replications on cheap targets with iid and AR(1) (ρ = 0.9)
  draws: the variance of the estimates divided by the mean squared NSE lies in 0.6 to 1.6,
  and the mean error is within 3 standard errors of zero.
- Savage-Dickey: Monte Carlo error and smoothing bias are tested separately.
- Fixtures: `|log BF − R| ≤ 1e-6`. A fixture that fails is compared with a `BigFloat`
  reference; if Julia matches that and R does not, the fixture is flagged in the file with
  the reason and excluded. R's `error` and `method` are stored as metadata only.
- References that do not involve R: three `BigFloat` cases per test to 1e-10, and the closed
  form for the proportion test at `p₀ = ½`, `r = 1`, where the marginal likelihood is
  `1/(n + 1)`.

Fixtures live in `test/fixtures/bayesfactor_r.toml`, read with the `TOML` standard library.
A header records the R version, the BayesFactor version and the date. `test/fixtures/generate.R`
is run by hand.

## 8. Repository, CI and registration

```
BayesFactors.jl/
├── Project.toml  LICENSE-MIT  LICENSE-APACHE  README.md  AGENTS.md  .JuliaFormatter.toml
├── .github/workflows/{CI,Docs,Format,TagBot,CompatHelper}.yml
├── src/BayesFactors.jl
├── src/{evidence,proposals,bridge,nse,diagnostics,comparison,savagedickey}.jl
├── src/tests/{ttest,proportion,correlation}.jl
├── ext/BayesFactorsFlexiChainsExt.jl
├── test/{Project.toml,runtests,aqua,bridge,nse,diagnostics,comparison,defaulttests,testmodels}.jl
├── test/fixtures/{generate.R,bayesfactor_r.toml}
├── test/turing/{Project.toml,runtests.jl,extraction.jl}
├── test/flexichains07/{Project.toml,runtests.jl}
└── docs/{Project.toml,make.jl,src/{index,evidence,comparison,tests,turing,method,api}.md}
```

- Licence: MIT OR Apache-2.0.
- CI: core tests, which never load Turing, on Julia `1.10` and `1` on Ubuntu and `1` on
  macOS and Windows. Turing tests in their own environment on Julia `1.10` and `1`, Ubuntu
  only. One FlexiChains 0.7 job. Coverage to Codecov.
- Formatting: JuliaFormatter, Blue style, checked in CI.
- Docs: Documenter, deployed to `gh-pages`, with a `DOCUMENTER_KEY` for tagged builds.
  `checkdocs = :exports` counts the module itself as exported, so the module docstring must
  appear in an `@docs` block.
- `docs/`, `test/turing/` and `test/flexichains07/` cannot name the package by path, because
  `[sources]` is not allowed. CI and local builds run `Pkg.develop` on the package in that
  environment first. Newer Julia versions (seen on 1.13.5) then write a `[sources]` section
  into the environment's `Project.toml`, which must not be committed. The core
  `test/Project.toml` does not need this: `Pkg.test()` adds the package itself.

Registration list for milestone 8:

1. Upper-bounded compat for every dependency, weak dependency and extra.
2. The registry's licence check finds an OSI licence in `LICENSE-MIT` or `LICENSE-APACHE`.
   Its name list does not include those file names, so it relies on the scan of all
   top-level files **[R: LicenseCheck.jl src/find_licenses.jl L9-19, L113]**. Confirm with
   `LicenseCheck.find_licenses(".")` before registering.
3. The owner comments `@JuliaRegistrator register` on the release commit. No tag is created
   by hand; TagBot tags after the merge.
4. New packages wait at least three days from the opening of the registry pull request
   **[R: JuliaRegistries/General README L74-78]**.

## 9. After the release

In `storopoli/Bayesian-Statistics`:

- `turing/21-bayes_factors-roaches.jl`, with the four models of script 20. Add the package
  under `[deps]` and `[compat]` in `turing/Project.toml`. Add `21` to `SLOW` in
  `.github/scripts/test-turing.sh` and to the matrix in `.github/workflows/models.yml`.
  Start at 4 × 5000 draws and stop when every NSE is below 0.1.
- A Bayes factor section in `slides/14-model_comparison.typ`, after the PSIS-LOO slides.

A blog post comparing LOO with Bayes factors on those four models. The effect of the prior on
the dispersion and zero-inflation parameters is the experiment's question, not a known
result: script 20's posterior means suggest that changing the dispersion prior shifts each
negative binomial evidence by about 3 log units and that most of it cancels between the two
negative binomial models.

## Open questions

| Question | Current answer |
|----------|----------------|
| FlexiChains 0.7 in compat | Only if the upgrade-based CI job passes |
| Models that need thread-safe evaluation | Rejected in v0.1 |
| Policy for `|r| = 1` in the correlation test | Undecided |
| Diagnostic thresholds | Set against the failure targets in milestones 3 and 5 |
