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
- [x] 3. Evidence layer: proposal, iteration, NSE, diagnostics (section 3)
- [x] 4. Turing extension and extraction suite (section 4)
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
code first uses it. Milestone 3 added `LinearAlgebra`, `Random`, `Statistics` (compat `1`),
LogDensityProblems, LogExpFunctions and MCMCDiagnosticTools. With those bounds, Julia 1.10.14
and 1.13.5 both resolve LogDensityProblems 2.2.1, LogExpFunctions 1.0.6 and
MCMCDiagnosticTools 0.3.20, and the core tests also pass on 1.10.14 with
MCMCDiagnosticTools 0.3.15 **[O]**. Test-only: StableRNGs `1`, Distributions `0.25`
(posterior sampling and reference densities), SpecialFunctions `2` (log-gamma in reference
values).

- MCMCDiagnosticTools gives `ess` (bridge weights), `mcse` (NSE, Savage-Dickey) and `rhat`.
  Releases before 0.3.15 are not used because 0.3.0 accepts only 3-d arrays **[R: v0.3.0
  src/ess_rhat.jl L260; v0.3.15 L263]**. At v0.3.20 all three take `(draws, [chains[,
  parameters...]])`: a vector is one chain, a matrix is `(draws, chains)`, and a 3-d array
  returns one value per parameter while a matrix returns a scalar **[R: src/ess_rhat.jl
  L226-227, src/utils.jl L197-215]**. `ess(x; kind = :basic)`, `mcse(x; kind =
  Statistics.mean)` (which is `std / √ess`, src/mcse.jl L45-51) and `rhat(x; kind = :rank)`
  return `Float64` values as described **[O]**.
- HypergeometricFunctions and SpecialFunctions are for the correlation test only.

Weak dependencies: DynamicPPL `0.42.14` and FlexiChains `0.6, 0.7`, with one extension,
`BayesFactorsFlexiChainsExt = ["DynamicPPL", "FlexiChains"]`, added in milestone 4. FlexiChains
0.7 stays in compat because its test passes (section 4) **[O]**. The Turing test environment
adds Turing `0.49`, AbstractMCMC `5`, Aqua, LogDensityProblems, LogExpFunctions, Logging,
SpecialFunctions, StableRNGs, Statistics and MCMCChains `7` (only to check the error for
another chain type); the FlexiChains 0.7 environment has no Turing.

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
               logdensities = nothing, warn = true, overlap_limit = 0.01,
               weight_share_limit = 0.2, chain_discrepancy_limit = 4.0,
               rhat_limit = 1.05, nse_limit = 0.1) -> BridgeEstimate
bridgesampling([rng,] model::DynamicPPL.Model, chain; kwargs...)   # extension
logevidence(e)
nse(e)
LogEvidence(value, nse = 0.0)   # analytic values or other estimators
```

- `ℓ` implements the LogDensityProblems interface: `capabilities` not `nothing`, `dimension`
  and `logdensity` **[R: LogDensityProblems v2.2.1 src/LogDensityProblems.jl L67-120]**.
  `bridgesampling` checks the first two and calls only `logdensity` and `dimension`. It is the
  unnormalised log posterior on the unconstrained scale, log-Jacobian and every normalising
  constant included. The interface allows a log density to be shifted by a constant (same
  file, L105-118); here the constant ends up in the log evidence, and the docstring says so.
- `draws` is `(draws, chains, parameters)`, or a matrix `(draws, parameters)` for one chain.
  The matrix layout is this package's own: MCMCDiagnosticTools reads a matrix as
  `(draws, chains)`, so a one-chain matrix is reshaped to `(draws, 1, parameters)` before any
  diagnostic call **[R: v0.3.20 src/ess_rhat.jl L226-227]**.
- `proposal = NormalProposal()` is fitted to the draws. `NormalProposal(μ, Σ)` is a fixed
  proposal (checked symmetric and positive definite); it ignores `split` and every draw goes
  into the estimator. `split = false` with a fitted proposal uses every draw both to fit and in
  the estimator.
- `nproposal` is `N₂`, the number of proposal draws; `nothing` means `N₁`, the number of
  posterior draws in the estimator.
- `logdensities` holds `logdensity(ℓ, θ)` at every posterior draw: size `(draws, chains)`, or
  a vector for a matrix of draws. It replaces the evaluation of `ℓ` at the posterior draws
  only; every value is checked, including the fitting half.
- Contract, stated in the docstring: the draws are stationary, equally weighted draws from
  the posterior of exactly this model and data.
- `BridgeEstimate <: AbstractEvidence` holds `logevidence`, `nse`, `failure` (the reason, or
  `nothing`), `converged`, `iterations`, `bisection`, `ndraws` (`N₁`), `nchains`, `nparams`,
  `nfit`, `nproposal`, `ess` (`N₁ₑ`), `s1`, `overlap`, `max_weight_share`,
  `chain_logevidence`, `chain_nse`, `chain_discrepancy`, `rhat_max`, `integer_params`, the
  proposal, the log ratios `l1` (a `(draws, chains)` matrix) and `l2`, and `flags`, the
  diagnostics that fired.
- A failed estimate has `logevidence = NaN` and `bayesfactor` refuses it.

```
BridgeEstimate
  log evidence: -146.2931 ± 0.0042 (NSE)
  4000 posterior draws (ESS 3120) in 4 chains, 4000 proposal draws, 5 parameters
  converged in 9 iterations, estimated overlap 0.87
  proposal: full covariance from 4000 draws
```

A last line `flags: ...` lists the diagnostics that fired. The log evidence is rounded to the
NSE's second significant digit.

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

1. **Split.** The first `⌊n/2⌋` draws of every chain fit the proposal; the rest go into the
   estimator. Tests also use independent fitting and evaluation draws, because adjacent halves
   of a short chain are still dependent.
2. **Proposal.** Multivariate normal with the mean and covariance of the fitting draws, through
   a Cholesky factor; sampling and log density written by hand. Checks, and what each failure
   does:
   - Fewer than 2 fitting draws, or a parameter with zero variance in them: error. A parameter
     constant over all draws, or over the draws that go into the estimator, is an error before
     that.
   - No more fitting draws than parameters: the diagonal, directly. A ridge on a rank-deficient
     estimate leaves directions with almost no variance, which ruins the overlap.
   - The condition number of the correlation matrix `R` of the fitting draws above `condlimit`
     (default `1e12`), or no Cholesky factor: a ridge `R + λI`, which is `Σ + λ diag(Σ)`, with
     `λ` the smallest value that gives condition number `condlimit/10`. The ridge is scaled by
     each parameter's own variance rather than the mean variance, which would swamp parameters
     on small scales. If the ridged matrix still fails, the diagonal.
   - The result records `covariance` (`:full`, `:ridge`, `:diagonal`, `:fixed`), `ridge` and
     `cond`, and a fallback fires the `:proposal` flag.

   The limit is a numerical safeguard: the proposal is the normal defined by its own factor,
   so an inaccurate factor costs nothing, while the ridge widens the posterior's thinnest
   direction. Two parameters with correlation `1 − 1e-12` (condition number `2e12`), 2000
   draws in the estimator: the full covariance gives NSE 0.0005; the ridge at `condlimit =
   1e10` widens the thin direction 45-fold in standard deviation (NSE 0.093, overlap 0.10),
   at `1e12` 4.5-fold (NSE 0.028, overlap 0.56) **[O]**.
3. **Sizes and weights.** `N₂ = N₁` proposal draws by default. `s₁ = N₁ₑ/(N₁ₑ + N₂)`, with
   `N₁ₑ` the median over parameters of `ess(...; kind = :basic)` on the evaluation draws,
   capped at `N₁`. This is a heuristic for correlated draws; the estimator is consistent for
   any `s₁`. `ess = false` uses `N₁`. `ess` gives `NaN` with a warning when the draws per chain
   it is given, halved, are at most 4 **[R: MCMCDiagnosticTools v0.3.20 src/ess_rhat.jl
   L469-480]**, so each chain needs at least 10 draws in the estimator: 19 per chain with
   `split = true`, not 20 as written before **[O]**. The NSE needs the same through `mcse`, so
   `ess = false` does not lift the requirement, and fewer draws are an error.
4. **Iteration, in log space.** With `l* = median(l₁)` and `ρ = log r`:
   - `log num = logsumexp_j[(l₂ⱼ − l*) − logaddexp(log s₁ + l₂ⱼ − l*, log s₂ + ρ)] − log N₂`
   - `log den = logsumexp_i[−logaddexp(log s₁ + l₁ᵢ − l*, log s₂ + ρ)] − log N₁`
   - `ρ ← F(ρ) = log num − log den`, starting from `ρ = 0`; `log p̂(y) = ρ + l*`.
5. **Stopping rule.** Stop when `|Δρ| = |F(ρ) − ρ| < tol`. At `maxiter`, switch to bisection on
   `F(ρ) − ρ`: bracket by doubling steps from the last iterate, then halve until
   `|F(ρ) − ρ| < tol` or the bracket cannot be split. Checked, with a condition **[O]**: the
   derivative of each log-sum in `ρ` is minus a weighted mean of `s₂e^ρ/(s₁e^x + s₂e^ρ)`,
   which lies in (0, 1), so `F′ = B − A` with `A, B ∈ (0, 1)` and `F′ ∈ (−1, 1)`; `F(ρ) − ρ`
   is strictly decreasing. It has exactly one root when every `l₁` is finite and at least one
   `l₂` is finite: `F` then tends to `log mean(e^{l₂})` as `ρ → ∞` and to
   `log(#finite l₂ / N₂) − log mean(e^{−l₁})` as `ρ → −∞`, both finite. If every `l₂` is
   `−Inf`, `F ≡ −Inf` and there is no root (rule 6). A test evaluates `F` independently in
   `BigFloat` and confirms both properties and the root. Since `|F′| < 1` everywhere, the
   distance of the fixed-point iterate to the root strictly decreases, so the iteration
   converges in exact arithmetic and bisection is a safeguard for slow cases. A test forces
   the fallback with `maxiter = 3` and `maxiter = 0` and gets the same answer to `1e-8`.
6. **Non-finite and degenerate inputs.**
   - Non-finite draws are an error.
   - `-Inf` at a proposal draw is valid and contributes zero.
   - `NaN` or `+Inf` anywhere, or `-Inf` at a posterior draw, is an error with the count.
   - All proposal draws at `-Inf` is a failed estimate.
   - Constant bridge terms give a variance term of exactly 0, decided before any ESS call.
7. **NSE.** With `p̂ = q/p̂(y)`, `f₁ = p̂/(s₁p̂ + s₂g)` at proposal draws and
   `f₂ = g/(s₁p̂ + s₂g)` at posterior draws,
   `RE² = Var(f₁)/(N₂ mean(f₁)²) + (mcse(f₂; kind = mean)/mean(f₂))²` and `nse = √RE²`.
   `mcse` runs on the `(draws, chains)` matrix of the `f₂` values, with the same `s₁` as the
   iteration. The NSE is validated against the spread over replications (section 7), not
   against another package's error estimate. Checked: this is the first-order relative error of
   the bridge estimator with bridge function `1/(s₁q + s₂rg)`, the two terms independent
   because the proposal draws are independent of the posterior draws. For the iterated
   estimator, linearising `mean_g[q h_r] − r mean_p[g h_r] = 0` around the true `r`, the terms
   from the dependence of `h_r` on `r` cancel, so the same formula holds for any `s₁`. The
   calibration in section 7 passes **[O]**.

Detected, with a field in the result, a flag in `flags`, and a warning when `warn = true`:

| Failure | How | Threshold keyword, default |
|---------|-----|----------------------------|
| Non-convergence | `converged = false` after the bisection fallback | `tol` |
| Proposal fallback | `proposal.covariance` is `:ridge` or `:diagonal` | `condlimit` of `NormalProposal`, `1e12` |
| Poor overlap | `overlap`, the mean over proposal draws of `2p̂/(p̂ + g)`, an estimate of `∫ 2pg/(p + g) ≤ 1`. It can exceed 1 and is not clamped | `overlap_limit`, 0.01 |
| A few draws dominating | `max_weight_share`: the largest term's share of the numerator or the denominator sum | `weight_share_limit`, 0.2 |
| Sensitivity to the evaluation subset | Rerun the iteration per chain with the shared proposal draws (`chain_logevidence`, `chain_nse`); `chain_discrepancy = max_j \|ℓ̂ⱼ − ℓ̂\| / nseⱼ`. Needs two chains. It cannot see symmetric separated modes; a regression test documents that | `chain_discrepancy_limit`, 4 |
| Chains that disagree | `rhat_max`, the largest rank-normalised split R-hat over parameters, from all draws | `rhat_limit`, 1.05 |
| Integer-valued column | `integer_params`; the extension rejects discrete latent variables | none |
| Large error | `nse` | `nse_limit`, 0.1 |

Changes from the earlier table, both **[O]**:

- The overlap was `mean(f₁)`, with the iteration's weights. As `s₁ → 0` that tends to
  `∫ p = 1` whatever the overlap; it equals 1 in the limit, because `p̂(y)` is then the
  importance sampling estimate. Observed: a two-mode target with one chain per mode has
  `N₁ₑ ≈ 5`, `s₁ = 0.0024` and `mean(f₁) = 0.999`, confirmed by quadrature. The same happens
  for `N₂ ≫ N₁`. Equal weights do not depend on the sample sizes.
- The per-chain rerun is compared through each chain's own NSE. The absolute spread grows with
  the NSE: 0.9 on a healthy five-parameter target with 4 × 20 draws, while the 0.3/0.7 mixture
  below gave only 0.22 to 0.4.

How the thresholds were set (`StableRNG`, iid draws unless stated) **[O]**:

- Healthy targets, t₅ and skew in 1, 5 and 20 parameters, 4 chains of 100 to 2000 iid draws,
  30 seeds each: `chain_discrepancy` at most 2.9, `max_weight_share` at most 0.14, `rhat_max`
  at most 1.043, `overlap` down to 0.066 on the 20-parameter skew target, whose estimates were
  still within 2.2 NSE. With 20 draws per chain these reach 5.8, 0.92, 1.17 and 0.006, with
  NSEs up to 1.2 in 20 parameters: too few draws, and the flags say so. Skew with AR(1) draws, ϕ = 0.9: with
  500 draws per chain (ESS about 25 per chain) `rhat_max` reaches 1.12 and fires, as it
  should for chains that short; with 2000 draws it is at most 1.03, and the other
  diagnostics stay quiet in both.
- Fixed proposal `N(δ, 1)` for `N(0, 1)`, 4000 draws, 50 seeds: the NSE stays calibrated
  (variance ratio 0.99 to 1.3) down to `δ = 6`, overlap 0.004 and weight share 0.12, and fails
  at `δ = 8` (overlap 5e-5, weight share 0.89, variance ratio 2.9). A proposal 16 times too
  wide in 5 dimensions fails the same way (overlap 2e-4, ratio 5.5, mean error −4.4 SE).
- Mixture of `N(±a, 1)`, one chain per mode: weights 0.3/0.7 give `chain_discrepancy` 5.5 to
  13 with 1000 draws per chain; equal weights give at most 1.6 (undetected), and R-hat is
  about 1.8 in both cases. With one chain per mode the ESS weighting drives `s₁` towards 0,
  and the pooled estimate stayed within 1.5 NSE of the truth in every case tried.
- The NSE limit 0.1 is the plan's. The nse flag fires before the NSE stops being calibrated.

Documented only: a mode no chain visited; modes with matching marginal moments; models whose
structure changes between draws **[R: DynamicPPL v0.42.14 src/logdensityfunction.jl
L172-177]**; improper priors; unnormalised terms added with `@addlogprob!`; models fitted to
different or differently transformed data.

## 4. Turing extension and the spike

Implemented in `ext/BayesFactorsFlexiChainsExt.jl` (milestone 4). Read at DynamicPPL v0.42.14
and FlexiChains v0.6.46 and v0.7.5. Run with Turing 0.49.1, DynamicPPL 0.42.14, FlexiChains
0.6.46, Bijectors 0.16.6 and ForwardDiff 1.5.1 on Julia 1.10.14 and 1.13.5, and with
FlexiChains 0.7.5 for the 0.7 test **[O]**.

```julia
# layout from the first draw: no prior draw, no use of the global RNG
v0 = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator(),
                     RawValueAccumulator(true))
_, v0 = init!!(model, v0, FromChain(chain, 1, 1), LinkAll())
# error if a prior in get_priors(v0) is discrete, or if the chain has a parameter that no
# name in get_raw_values(v0) subsumes or is subsumed by (`:=` names are included)
ldf = LogDensityFunction(model, getlogjoint_internal, v0)

vi0 = OnlyAccsVarInfo(LogPriorAccumulator(), LogJacobianAccumulator(),
                      LogLikelihoodAccumulator(), VectorParamAccumulator(ldf))
for j in 1:nchains, i in 1:niters              # positional, whatever the chain's labels
    _, vi = init!!(model, vi0, FromChain(chain, i, j), LinkAll())
    θ[i, j, :] .= get_vector_params(vi)        # copy: the accumulator reuses its buffer
    lp[i, j]    = getlogjoint_internal(vi)
    # getlogjoint(vi) against the chain's stored logjoint, every draw
end
# logdensity(ldf, θ[i, j, :]) against lp[i, j] at 10 draws spread over the chains
bridgesampling(rng, CheckedLogDensity(ldf, model, vi0), θ; logdensities = lp, kwargs...)
```

`FromChain(chain, i, j)` wraps `InitFromParams(chain, i, j, nothing)`: it names the variable
when the chain has no value for it or stores `missing`, and converts continuous scalars and
vectors to the distribution's float type (cost, below). `CheckedLogDensity` evaluates a
proposal draw through `InitFromVector(x, ldf)` with the same accumulators, so that a draw at
which the model has other variables is an error.

| Call | Read at (DynamicPPL v0.42.14 unless stated) |
|------|---------|
| `LogDensityFunction(model, getlogdensity, oavi::OnlyAccsVarInfo)` | `src/logdensityfunction.jl` L359-376 |
| `LogDensityProblems.logdensity(ldf, x)`, `dimension(ldf)` | same file, L529-547, L567-569 |
| `InitFromVector(x, ldf)` | same file, L660-673 |
| `getlogjoint_internal(vi) = logprior + loglikelihood − logjac` | `src/abstract_varinfo.jl` L24-25 |
| `VectorParamAccumulator(ldf)`, `get_vector_params(vi)` | `src/accumulators/vector_params.jl` L19-26, L131-141 |
| `VectorValueAccumulator()`, `get_vector_values` | `src/accumulators/vector_values.jl` L58; `src/onlyaccs.jl` L77-79 |
| `RawValueAccumulator(include_colon_eq)`, `get_raw_values` | `src/accumulators/raw_values.jl` L17-33 |
| `PriorDistributionAccumulator()`, `get_priors(vi)` | `src/accumulators/priors.jl` L1-18 |
| `OnlyAccsVarInfo(accs...)` | `src/onlyaccs.jl` L23-25 |
| `init!!(model, vi, init_strategy, transform_strategy)` | `src/model.jl` L816-823 |
| `init(rng, vn, dist, strategy)`, `InitFromParams` on a `VarNamedTuple` | `src/contexts/init.jl` L13, L171-190 |
| `LinkAll()`, `requires_threadsafe` | `src/transformed_values.jl` L188-189; `src/model.jl` L103-107 |
| Exports | `src/DynamicPPL.jl` L90-176 |
| Chains store `logjoint` by default | `src/chains.jl` L77-90 |
| `InitFromParams(chain, iter, chain_index, fallback)` | FlexiChains v0.6.46 `ext/FlexiChainsDynamicPPLExt.jl` L282-289, L357-391 |

What the design depends on, each **[O]** unless marked:

- The fallback must be `nothing`. A variable missing from the chain then throws `Variable σ
  not found in chain and no fallback strategy provided.` (an `ErrorException`), which
  `FromChain` turns into an `ArgumentError` naming the variable and saying that the chain
  was not sampled from this model. The default fallback, `InitFromPrior()`, draws it from its
  prior without a message, and the `LogDensityFunction` gains a dimension.
- The converse is silent in DynamicPPL: a chain variable that the model does not have is
  ignored. A chain sampled with σ, used with `fix(model, (; σ = 1.0))`, gave numbers; only
  the stored `logjoint` differed. The extension compares `FlexiChains.parameters(chain)` with
  the names in `get_raw_values(v0)` using `subsumes` in both directions, so a chain key `x`
  matches model variables `x[1]` and `x[2]`.
- FlexiChains' own `reevaluate` cannot be used. It hard-codes `UnlinkAll()` (L424), so
  `logjoint(model, chain)` gives constrained-space densities without the Jacobian **[R]**.
- `get_vector_params` returns the accumulator's own buffer and `reset` keeps it
  (`vector_params.jl` L89-92, L140), so each row is copied.
- Stored `logjoint`: Turing stores it under `FlexiChains.Extra(:logjoint)`. The recomputed
  `getlogjoint(vi)` is compared at every draw, since it costs nothing extra, with
  `|r − s| ≤ 1e-8 max(1, |s|)`; draws whose stored value is `missing` are skipped, and a
  chain without the key is not checked. Within the tolerance in every case tried (0 in the
  spike); a change of `1e-6` at one draw fires, a relative change of `1e-10` does not. With
  one data point changed, every draw differs.
- Spot check: `logdensity(ldf, θ[i, j, :])` against `lp[i, j]` at 10 draws spread over all
  chains, same tolerance. It fires for a model that calls `rand` outside a tilde statement
  when the chain has no stored `logjoint`; with one, the `logjoint` check fires first.
- Discrete latent variables: a `Poisson` latent is extracted silently as θ = 2.0 (its
  `DynamicLink` is the identity). `d isa Distribution{<:Any,Discrete}` on
  `values(get_priors(v0))` finds it, and `Bernoulli` in a `filldist`; the error names all of
  them.
- Thread-safe models: `setthreadsafe(model, true)` evaluates to the same draws when no
  tilde statement runs in a thread. Rejected anyway, as planned, because threaded tilde
  statements were not tested; the error points to `@addlogprob!` outside the threaded loop.
- Models whose variables depend on parameter values (`if a > c; b ~ Normal(); end`), the
  case DynamicPPL warns about (`src/logdensityfunction.jl` L172-177): a variable absent at a
  later draw makes `get_vector_params` throw ("Some indices ... were not set"), one present
  at a later draw is a `KeyError` from the ranges, and a chain that stores `missing` for it
  at the first draw fails the variable check. At a proposal draw, `logdensity(ldf, x)`
  silently drops the variable's prior term. `CheckedLogDensity` makes each of these an
  `ArgumentError`, tested with posterior draws on one side of `c` and proposal draws on the
  other. Not detected: a model whose variables stay the same but whose supports change with
  a parameter.
- Every DynamicPPL name used is exported by DynamicPPL 0.42.14. `using DynamicPPL` clashes
  with `Base.split` (`src/DynamicPPL.jl` L81), so the extension imports names explicitly.
  Distributions is reached as `DynamicPPL.Distributions`, since it is not a dependency here.
- Cost: FlexiChains stores values as `Matrix{<:Any}`, so with `InitFromParams(chain, …)` the
  rest of the model runs with dynamic dispatch. A model with 300 observations in a loop,
  4 × 2000 NUTS draws: the extraction loop took 1.2 s warm (NUTS itself 0.5 s); with a
  `NamedTuple` of the same values, 0.03 s. Converting each value to a type inferred from its
  distribution (`float(eltype(d))`, or a `Vector` of it) brings the whole extraction to 0.11 s
  warm, 1.1 s on the first call. The same model with `y ~ MvNormal(...)` takes 0.12 s.
  Proposal draws through `CheckedLogDensity` cost about 1.2 times `logdensity(ldf, x)`.
- Ambiguities: methods for `(model, ::AbstractArray{<:Real})` exist only to resolve
  ambiguities with the core methods and throw an `ArgumentError`. Aqua checks ambiguities in
  a fresh process that does not load the extension, so `test/turing` runs
  `Test.detect_ambiguities(BayesFactors, ext)` (empty) and Aqua's piracy check on the
  extension with `bridgesampling` treated as its own.

`using Turing, BayesFactors` loads the extension: in an environment whose only dependencies
are Turing and BayesFactors it loads, and `using DynamicPPL` fails ("Package DynamicPPL not
found in current path") **[O]**. `test/turing/Project.toml` lists DynamicPPL and
FlexiChains because the tests name them.

Other chain types are an `ArgumentError` that names the type: an `MCMCChains.Chains`, which
Turing 0.49.1 still returns with `chain_type = MCMCChains.Chains` once MCMCChains 7.8.1 is
loaded, a `FlexiChain{Symbol}`, or anything else **[O]**.

Turing test models that put a Beta-distributed probability into `Binomial(n, p)` need
`Binomial(n, p; check_args = false)`. Without it NUTS threw a `DomainError` on each of five
seeds: a linked `p` saturates to 1.0 as a ForwardDiff `Dual` with a non-zero partial, for which
`p <= one(p)` is `false`, and the argument check throws. The density is unchanged
**[O: ForwardDiff 1.5.1, Distributions 0.25.136, Bijectors 0.16.6]**.

FlexiChains 0.6 and 0.7, kept in compat as `0.6, 0.7`:

- 0.6 is what every Turing 0.49 user has. There `VNChain === FlexiChain{AbstractPPL.VarName}`
  **[R: v0.6.46 src/FlexiChains.jl L87]**.
- In 0.7, `VNChain` is `FlexiChain{VarNames.VarName}`, and `InitFromParams(chain, …)` exists
  only for the old key type **[R: v0.7.5 ext L348-355, L384-385]**.
- The extension dispatches on `FlexiChain{<:DynamicPPL.VarName}`. A second method, defined
  only when `FlexiChains.VNChain` is not covered by the first (that is, under 0.7), accepts
  the 0.7 `VNChain` and calls `FlexiChains.downgrade` **[R: v0.7.5 ext L73-88]**.
- `test/flexichains07` has no Turing. It builds an old-key chain from exact posterior draws
  of the Gamma-Poisson model with `ParamsWithStats` and
  `AbstractMCMC.from_samples(FlexiChain{DynamicPPL.VarName}, …)`, upgrades it with
  `FlexiChains.upgrade`, checks that the key type changed, and gets bit-identical evidence
  from both, within `5·nse + 0.01` of the exact value, on Julia 1.10.14 and 1.13.5 with
  FlexiChains 0.7.5 and DynamicPPL 0.42.14 **[O]**. CI runs it on Julia `1`.

For the Turing docs page (milestone 7):

- The method is documented in a "Turing models" section of the `bridgesampling` docstring,
  so the docs build does not load Turing. A Turing page should use plain `julia` blocks, not
  `@example`, unless Turing is added to `docs/Project.toml`.
- The README example in section 2 runs as written; both evidences are finite with no flags
  and NSE below 0.02. With one thread `MCMCThreads()` warns that chains run serially. On
  Julia 1.10.14 it gives log evidences −41.785 ± 0.0015 (null) and −42.341 ± 0.0025 (alt),
  so log BF₁₀ ≈ −0.56: these data slightly favour the null. A README that wants to show
  evidence for an effect needs a larger shift or more data **[O]**.
- Points for users: pass the model object that was sampled, with the same data; a chain of
  another type, discrete latent variables and `setthreadsafe` are errors; fixed variables
  have no prior term; `:=` quantities are ignored; thinning and relabelling do not matter;
  `Binomial(n, p; check_args = false)` for a Beta-distributed `p` under NUTS.

### Spike (milestone 2)

Turing 0.49.1, NUTS, four chains of 2000 draws after warm-up; a throwaway bridge sampler
without NSE and with `s₁ = N₁/(N₁ + N₂)`. Each exact log evidence agrees with quadrature of
likelihood times prior to 2e-14. All criteria pass **[O]**:

| Criterion | Beta-binomial | Gamma-Poisson | Normal, unknown mean and variance |
|-----------|---------------|---------------|-----------------------------------|
| 1. max `\|logdensity(ldf, θ[i, j, :]) − lp[i, j]\|`, every draw, after filling (≤ 1e-8) | 8.0e-15 | 0 | 0 |
| 2. `\|log p̂(y) − exact\|` (≤ 0.05) | 0.0011 | 0.00042 | 0.0038 |
| 3. distinct rows = distinct chain draws; max relative error of the inverse link | 6757; 1.1e-16 | 7039; 0 | 7064; 0 |
| 4. variable absent from the chain throws | yes | | |
| 5. max `\|getlogjoint(vi) − stored\|`; draws that differ after changing one data point | 0; 100% | 0; 100% | 0; 100% |

Criterion 4 was run on the Beta-binomial with an added `z ~ Normal(0, 1)`. The fallbacks F1
(`to_vector_params(get_vector_values(vi), ldf)`) and F2 (`InitFromParams` on
`FlexiChains.parameters_at(chain; iter = i, chain = j)`) were not needed and not run. The
spike's models and closed forms are now the end-to-end tests in `test/turing/evidence.jl`.

Registry name: AutoMerge is now a package of its own. With AutoMerge 2.0.0,
`meets_name_match_check` and `meets_distance_check` pass for `BayesFactors` against General
(registry tree `ab0d30c9`) **[O]**.

### Extraction suite (milestone 4)

`test/turing/extraction.jl`. Chains of known draws are built as Turing builds them
(`ParamsWithStats` on `InitFromParams` of the values, then `AbstractMCMC.from_samples`), with
no sampler. Each working case is checked at every draw against a hand-computed transform
and a hand-written unconstrained log density, through the extracted `lp`,
`logdensity(ldf, θ)` and `CheckedLogDensity`. No case gave wrong numbers silently **[O]**.

| Case | Outcome |
|------|---------|
| `x[i] ~ Exponential` elementwise, stored by Turing as one key `x` | correct |
| the same model, chain keyed `x[1]`, `x[2]` | correct; needs FlexiChains' skeleton `structures` (a `MethodError` inside FlexiChains without it), and DynamicPPL warns that it guesses the size of `x` |
| `x ~ filldist(Exponential, 2)`, keyed `x`, and keyed `x[1]`, `x[2]` | correct |
| `w ~ Dirichlet(3)`: stick-breaking, `θₖ = logit(zₖ) + log(K − k)`, 2 coordinates | correct |
| prefixed submodels `a ~ to_submodel(inner())`, keys `a.s`, `b.s` | correct |
| `d := 2μ`: stored in the chain, not a parameter | correct |
| `model \| (; y)` conditioned; `fix(model, (; σ))`, no prior term for σ | correct |
| `y = [1.0, missing]`: `y[2]` is a parameter, stored as `y[2]` | correct |
| chain storing `missing` for a parameter | `ArgumentError` naming the variable and draw (was a `MethodError` in Bijectors) |
| thinned, chains swapped, iterations and chains relabelled | correct; evidence bit-identical to the unrelabelled chain |
| `k ~ Poisson`, `j ~ filldist(Bernoulli)` | `ArgumentError` naming k and j |
| `setthreadsafe(model, true)` | `ArgumentError`; `setthreadsafe(model, false)` works |
| variables that depend on a parameter, at posterior or proposal draws | `ArgumentError` |

Each guard has a firing and a quiet test in the same file: missing variable, extra chain
variable, stored `logjoint`, spot check, unsupported chain types. End to end
(`test/turing/evidence.jl`): NUTS, 4 × 2000 draws, on the three spike models and a
normal-inverse-gamma regression with three coefficients and 30 observations, each within
`5·nse + 0.01` of the exact value with `nse ≤ 0.02` and no flags; and the README example
**[O]**.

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
  normal proposal (mean moved by half a standard deviation, covariance scaled by 0.8² for t₅
  and 1.3² for skew). The skew target is a sinh-arcsinh transform of a standard normal
  followed by a linear map, normalised by the change of variables. Each reference is checked
  once by another route in `test/bridge.jl`: the t₅ density against Distributions'
  `MvTDist`, both targets in one dimension by trapezoidal quadrature after `x = sinh(t)`
  (to 1e-12), Beta-binomial, Gamma-Poisson and normal-normal by the same quadrature, and the
  regression by `log q(θ) − log p(θ | y)` with the posterior density from Distributions.
- Conjugate models: normal-normal, Beta-binomial, Gamma-Poisson, normal-inverse-gamma
  regression; in the core with hand-written transforms (milestone 3, `test/testmodels.jl`),
  and in the extension as Turing models sampled with NUTS, with the normal model of unknown
  mean and variance in place of normal-normal (milestone 4, `test/turing/evidence.jl`)
  **[O]**.
- Invariance: adding ±1000 to the log density shifts the log evidence by that amount to
  rounding (difference 0.0 in the test case; asserted to 1e-10) and leaves the diagnostics
  unchanged to about 1e-14 relative, ESS and R-hat identical **[O]**. Unequal `N₁` and `N₂`
  (`N₂` = 200 and 20000 for `N₁` = 2000), and ESS weights far from ½ (`s₁ < 0.05` from AR(1)
  draws with ϕ = 0.98, `s₁ > 0.95` with 100 proposal draws).
- Failure targets, each chosen to trigger one diagnostic: no overlap; a two-mode mixture with
  one chain per mode, asymmetric (detected) and symmetric (documented as undetected); a
  forced bisection fallback; a constant parameter. `test/diagnostics.jl` has a firing and a
  quiet case for every diagnostic in section 3.

Tolerances:

- Every stochastic test uses `StableRNG`. No hard-coded stochastic values.
- Accuracy: `|estimate − exact| ≤ 5·nse + 0.01`, and `nse` below a cap set per case.
- NSE calibration, over 200 replications on cheap targets with iid and AR(1) (ρ = 0.9)
  draws: the variance of the estimates divided by the mean squared NSE lies in 0.6 to 1.6,
  and the mean error is within 3 standard errors of zero. Implemented on the two-parameter
  skew target, iid 4 × 500 draws and AR(1) 4 × 1000 draws (AR(1) on the normal scale, then
  the transform, so the chain is stationary with the target as its margin), each with the
  proposal fitted to the first halves and fitted to an independent second set of draws
  **[O]**:

  | Draws | Fitting draws | Variance ratio | Mean error / SE | RMS NSE |
  |-------|---------------|----------------|-----------------|---------|
  | iid | first halves | 0.91 | 1.02 | 0.024 |
  | iid | independent | 0.93 | −1.82 | 0.017 |
  | AR(1) | first halves | 0.82 | −2.23 | 0.025 |
  | AR(1) | independent | 0.85 | −1.39 | 0.017 |

  The same on 1000 other seeds, first halves: iid 0.89 and 0.74, AR(1) 1.06 and −0.29, so
  the −2.23 is chance, not bias.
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
├── test/turing/{Project.toml,runtests.jl,extraction.jl,evidence.jl}
├── test/flexichains07/{Project.toml,runtests.jl}
└── docs/{Project.toml,make.jl,src/{index,evidence,comparison,tests,turing,method,api}.md}
```

- Licence: MIT OR Apache-2.0.
- CI: core tests, which never load Turing, on Julia `1.10` and `1` on Ubuntu and `1` on
  macOS and Windows. Turing tests in their own environment on Julia `1.10` and `1`, Ubuntu
  only. One FlexiChains 0.7 job, Julia `1`. Coverage to Codecov; the Turing and FlexiChains
  0.7 jobs run with `--code-coverage=@` and report `src` and `ext`.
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
| Diagnostic thresholds | Evidence layer set in milestone 3 (section 3); Savage-Dickey in milestone 5 |
