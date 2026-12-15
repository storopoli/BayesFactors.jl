# Diagnostics

[`bridgesampling`](@ref) and [`savagedickey`](@ref) check their own results. Each check
that fails adds a symbol to the result's `flags` field and, with `warn = true` (the
default), prints a warning. The values behind the checks are fields of the result, so they
can be inspected whether or not a flag fired. The thresholds are heuristics, set against
deliberately broken targets in the package's test suite, and each can be changed with a
keyword, to a finite value ≥ 0.

A flag means that the estimate or its NSE should not be trusted as it is. No flag does not
mean that the estimate is right: the last section lists what the checks cannot see.

## Bridge sampling

| Flag | Field | Fires when | Default |
|:-----|:------|:-----------|:--------|
| `:failed` | `failure` | the estimate failed; `logevidence` and `nse` are `NaN` | |
| `:convergence` | `converged` | the iteration did not reach `tol`, even after the bisection fallback | `tol = 1e-10` |
| `:proposal` | `proposal.covariance` | the fitted proposal used the ridge or the diagonal fallback | `condlimit = 1e12` |
| `:overlap` | `overlap` | the estimated overlap of posterior and proposal is below the limit | `overlap_limit = 0.01` |
| `:weight_share` | `max_weight_share` | one term carries more than this share of either sum of the estimator | `weight_share_limit = 0.2` |
| `:chain_discrepancy` | `chain_discrepancy` | some chain's own estimate differs from the pooled one by more than this many of its NSEs, or some chain's estimate or NSE is not finite | `chain_discrepancy_limit = 4.0` |
| `:rhat` | `rhat_max` | the largest rank-normalised split R-hat over parameters exceeds the limit, or R-hat is `NaN` for some parameter | `rhat_limit = 1.05` |
| `:integer` | `integer_params` | some parameter takes only integer values | |
| `:nse` | `nse` | the NSE exceeds the limit | `nse_limit = 0.1` |

A failed estimate has only the `:failed` flag. The others are checked in the order of the
table.

`:failed` means that the log density was `-Inf` at every proposal draw, that the iteration
produced a value that is not finite, or that the NSE is not finite; `failure` says which.
The first happens with a fixed proposal outside the support, or with a posterior squeezed
against a bound on an untransformed scale. The last happens when the Monte Carlo standard
error of the bridge terms at the posterior draws cannot be computed, for example when all
of them are equal but one.

`:convergence` points to a numerical problem. In exact arithmetic the iteration converges
from any starting point (see [Method](method.md)), and the bisection fallback locates the
root to floating-point resolution. If it fires, look at `e.iterations` and at the log
ratios `e.l1` and `e.l2` for extreme values.

`:proposal` means that the covariance of the fitting draws could not be used as it is.
With no more fitting draws than parameters only the variances are used; otherwise the
correlation matrix had a condition number above `condlimit` (nearly collinear parameters)
or no Cholesky factor, and a ridge was added. Both widen the proposal and lower the
overlap. More draws, or a parametrisation without near-linear dependence between
parameters, avoid it.

`:overlap` uses the mean over proposal draws of ``2\hat p/(\hat p + g)``, with ``\hat p``
the estimated normalised posterior density. It estimates ``\int 2 p g/(p + g)\, d\theta =
1 - \tfrac12 \int (p - g)^2/(p + g)\, d\theta``, which is 1 when the proposal equals the
posterior and 0 when they do not overlap. The estimate can slightly exceed 1. A low value
means that the posterior is far from normal on the scale of the draws: heavy tails, strong
skewness, several modes, or a bounded parameter left untransformed. A better scale for the
parameters helps. More draws reduce the NSE but do not remove the mismatch.

`:weight_share` fires when one draw dominates the numerator or the denominator sum of the
estimator. The estimate then rests on a handful of draws, and the NSE may understate its
error. The causes and remedies are those of poor overlap.

`:chain_discrepancy` reruns the estimator once per chain, with that chain's posterior draws
and all the proposal draws, and compares each estimate with the pooled one in units of the
chain's own NSE. It fires when the chains disagree about the evidence, typically because
they sit in different modes with different posterior mass. It also fires when some chain's
own estimate or NSE cannot be computed; `chain_discrepancy` is then `NaN`. It needs at
least two chains: with one, `chain_discrepancy` is `NaN` and the flag stays quiet. Run more
chains for longer, and check the sampler.

`:rhat` is the rank-normalised split R-hat of each parameter, computed from all the draws,
fitting half included. A value above 1.05 says that the chains disagree with each other,
so the draws are unlikely to represent the posterior. Sample longer, or reparametrise.
R-hat is `NaN` for a parameter whose draws give it nothing to compare, such as one that
alternates between two values on either side of its median. That fires the flag too, and
`rhat_max` is then the largest R-hat over the other parameters.

`:integer` fires for a parameter whose draws are all integers. Bridge sampling needs
continuous parameters. A discrete parameter must be summed out of the model or
conditioned on. The Turing extension rejects discrete latent variables before this check.

`:nse` fires above 0.1, a relative error of about 10% in the evidence. More posterior draws
reduce one part of the NSE, more proposal draws (`nproposal`) the other. If the NSE stays
large while the draws grow, look at `:overlap` and `:weight_share`.

### Two examples

Both examples pass `warn = false`, so the flags appear only in the printed result. A
standard normal target with a fixed proposal centred 8 standard deviations away: the
proposal and the posterior hardly overlap, a single draw carries most of the weight, and
the NSE is large.

```@example diag
using BayesFactors, LogDensityProblems, StableRNGs

struct StandardNormal end
LogDensityProblems.capabilities(::Type{StandardNormal}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.dimension(::StandardNormal) = 1
LogDensityProblems.logdensity(::StandardNormal, θ) = -θ[1]^2 / 2 - log(2π) / 2

rng = StableRNG(1)
draws = randn(rng, 1_000, 4, 1)
proposal = NormalProposal([8.0], fill(1.0, 1, 1))
e = bridgesampling(rng, StandardNormal(), draws; proposal, warn = false)
```

A mixture ``0.3\, N(-4, 1) + 0.7\, N(4, 1)``, whose log evidence is 0, with one chain in
each mode. Each chain is an exact sample from one component, but the two chains give the
modes equal weight where the target gives them 0.3 and 0.7. R-hat sees that the chains
disagree, and the per-chain estimates see that the chains imply different evidences:

```@example diag
struct Mixture
    w::Float64
end
LogDensityProblems.capabilities(::Type{Mixture}) = LogDensityProblems.LogDensityOrder{0}()
LogDensityProblems.dimension(::Mixture) = 1
function LogDensityProblems.logdensity(m::Mixture, θ)
    x = θ[1]
    return log(m.w * exp(-(x + 4)^2 / 2) + (1 - m.w) * exp(-(x - 4)^2 / 2)) - log(2π) / 2
end

rng = StableRNG(1)
draws = reshape(hcat(randn(rng, 1_000) .- 4, randn(rng, 1_000) .+ 4), 1_000, 2, 1)
e = bridgesampling(rng, Mixture(0.3), draws; warn = false)
```

```@example diag
e.chain_logevidence, e.chain_nse, e.chain_discrepancy, e.rhat_max
```

The pooled estimate is close to the true value of 0 in this case, but nothing in the draws
guarantees that, and the flags say so. With equal weights, ``0.5\, N(-4, 1) + 0.5\,
N(4, 1)``, the same draws give per-chain estimates that agree, and only R-hat fires:

```@example diag
e = bridgesampling(rng, Mixture(0.5), draws; warn = false)
e.flags, e.chain_discrepancy
```

## Flags in comparisons

[`bayesfactor`](@ref) and [`posterior_probabilities`](@ref) carry the flags of each
bridge sampling estimate into their result, in its `flags` field, and print them. Each
also emits one warning that names the models whose estimates have flags; `warn = false`
silences it. The last estimate above against the exact log evidence of 0:

```@example diag
bayesfactor(e, LogEvidence(0.0); models = ("bridge", "exact"), warn = false)
```

## Savage-Dickey

| Flag | Fires when | Default |
|:-----|:-----------|:--------|
| `:failed` | no posterior draw, or no prior draw, lies within 4 bandwidths of ``\theta_0`` on the unconstrained scale, or the NSE of a density estimate cannot be computed; `logbf` and `nse` are `NaN` | |
| `:nse` | the NSE of the log Bayes factor exceeds the limit | `nse_limit = 0.1` |
| `:kish` | fewer than this many effective posterior draws under the kernel | `kish_limit = 30` |
| `:smoothing` | the posterior log density estimate at bandwidth ``h/2`` minus that at ``2h`` exceeds this many NSEs, and 0.05, in absolute value | `smoothing_limit = 8` |
| `:prior_kish`, `:prior_smoothing` | the same for the prior draws, when the prior is given by draws | as above |

`:failed` means that the draws say nothing about the density at ``\theta_0``. For the
posterior draws, the Bayes factor for the alternative is then very large, and the draws
cannot estimate it; bridge sample the two models instead. It also means that the NSE of a
density estimate could not be computed, as when all draws but one are equal.

`:kish` uses the Kish effective number of draws under the kernel, ``(\sum_i k_i)^2 /
\sum_i k_i^2`` with ``k_i`` the kernel weights. Below about 30 the NSE understates the
error, because a handful of draws carry the estimate. More draws help, and so does a null
value nearer the bulk of the posterior.

`:smoothing` compares the estimates at half and twice the bandwidth. The smoothing bias
grows as ``h^2``, so the bias at ``h`` is about the change divided by 3.75, and a change of
8 NSEs is a bias of about 2 NSEs. It fires when the density has a sharp feature at
``\theta_0`` (a narrow peak, or the null between two modes), or when the bandwidth given is
too large. A smaller bandwidth trades bias for NSE; for a prior with a closed form, pass
the distribution instead of draws.

`:nse` fires above 0.1. More draws reduce it.

The flags of a Savage-Dickey estimate describe the estimate as a whole, so they stay in
one vector, and `inv` keeps them as they are.

## What no diagnostic detects

Bridge sampling sees the draws it is given, the log density at those draws, and the log
density at the proposal draws. Every check works on those, so it cannot detect:

- a mode that no chain visited;
- separated modes of the same shape and weight, one per chain: the per-chain estimates
  agree, although `:rhat` fires;
- a log density that is not the model's: a missing normalising constant, a missing or
  wrong log-Jacobian, a term added without its constant, or the log density of another
  model or another data set (the Turing extension compares the chain's stored log joint
  with the model, which catches different data);
- an improper prior, whose evidence is not defined;
- in the core method, a model whose set of parameters changes with their values (the
  Turing extension catches a change of variables, but not a support that changes with a
  parameter value);
- evidences of models fitted to different data, or to differently transformed data,
  which are densities of different things and cannot be compared.

The Savage-Dickey ratio cannot check its own validity: that ``M_0`` is the restriction of
``M_1``, that the prior of the other parameters under ``M_0`` is their conditional prior
under ``M_1``, and that both densities of ``\theta`` are continuous at ``\theta_0``. If any
of them fails, the estimate is not the Bayes factor, and nothing in the result says so. For
a heavy-tailed prior given by draws, the smoothing bias at a sharp peak can exceed the NSE
without `:prior_smoothing` firing.

Neither method can say whether the prior is a sensible one. The Bayes factor depends on
it, often strongly; see [Comparing models](comparison.md).
