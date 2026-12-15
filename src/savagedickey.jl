# Savage-Dickey density ratio: BF₁₀ = p(θ₀ | M₁) / p(θ₀ | y, M₁), with the posterior density
# at θ₀ (and, for prior draws, the prior density) estimated by a Gaussian kernel on the
# unconstrained scale.

const DEFAULT_SD_LIMITS = (; nse_limit=0.1, kish_limit=30.0, smoothing_limit=8.0)

# Smallest |Δ| for the smoothing flag, on the log scale.
const SMOOTHING_FLOOR = 0.05

# Beyond this many bandwidths from every draw the kernel sum is the kernel's own tail.
const FAR_BANDWIDTHS = 4.0

# One kernel density estimate at the null value.
const DensitySummary = NamedTuple{
    (:logdensity, :nse, :bandwidth, :sensitivity, :kish, :ndraws, :nchains),
    Tuple{Float64,Float64,Float64,Float64,Float64,Int,Int},
}

"""
    SavageDickeyEstimate <: AbstractBayesFactor

The result of [`savagedickey`](@ref): a Bayes factor of the alternative (the parameter
free) over the null (the parameter fixed at `θ0`), with the density estimates behind it.
[`logbf`](@ref), [`nse`](@ref) and `inv` work as for [`BayesFactor`](@ref); `inv` keeps
the diagnostics.

Fields:

- `logbf`, `nse`: the log Bayes factor and its numerical standard error (Monte Carlo
  error of the density estimates only). Both are `NaN` for a failed estimate, and
  `failure` then holds the reason (otherwise `nothing`).
- `models`, `label`: as for [`BayesFactor`](@ref).
- `θ0`, `support`: the null value and the support `(lo, hi)` of the parameter.
- `transform`: the map to the unconstrained scale, `:identity`, `:log_lower`
  (`log(θ − lo)`), `:log_upper` (`log(hi − θ)`) or `:logit`.
- `logprior`, `logposterior`: the log prior and log posterior densities at `θ0` on the
  original scale. `savagedickey` returns `logbf = logprior − logposterior`; `inv` negates
  `logbf` and keeps both densities.
- `posterior`: the kernel estimate from the posterior draws, a named tuple with
  `logdensity`, `nse`, `bandwidth` (on the unconstrained scale), `sensitivity`, `kish`,
  `ndraws` and `nchains`.
- `prior`: the same for the prior draws, or `nothing` when the prior density is exact.
- `flags`: the diagnostics that fired, as symbols, whether or not `warn` was set. They
  describe the estimate as a whole, so `flags` is one vector, where a
  [`BayesFactor`](@ref) holds one per model, and `inv` keeps it unchanged.

`sensitivity` is the log density estimate at `θ₀` with bandwidth `h/2` minus the log
density estimate at `θ₀` with bandwidth `2h`, both on the unconstrained scale. The smoothing
bias of a kernel estimate grows as `h²` for small `h`, so the bias of `log f̂` at `h` is
roughly `−sensitivity / 3.75`. It is reported apart from the NSE and never added to it.
`kish` is the Kish effective number of draws under the kernel, `(Σkᵢ)² / Σkᵢ²` with `kᵢ`
the kernel values.

Stable API: [`logbf`](@ref), [`nse`](@ref), `inv` and the fields `failure`, `models`,
`label` and `flags`; the other fields are for inspection and may change between minor
versions, and the positional constructor is not public.
"""
struct SavageDickeyEstimate <: AbstractBayesFactor
    logbf::Float64
    nse::Float64
    failure::Union{Nothing,String}
    models::Tuple{String,String}
    label::String
    θ0::Float64
    support::Tuple{Float64,Float64}
    transform::Symbol
    logprior::Float64
    logposterior::Float64
    posterior::DensitySummary
    prior::Union{Nothing,DensitySummary}
    flags::Vector{Symbol}
end

logbf(sd::SavageDickeyEstimate) = sd.logbf
nse(sd::SavageDickeyEstimate) = sd.nse

function Base.inv(sd::SavageDickeyEstimate)
    return SavageDickeyEstimate(
        -sd.logbf,
        sd.nse,
        sd.failure,
        reverse(sd.models),
        sd.label,
        sd.θ0,
        sd.support,
        sd.transform,
        sd.logprior,
        sd.logposterior,
        sd.posterior,
        sd.prior,
        sd.flags,
    )
end

function Base.show(io::IO, sd::SavageDickeyEstimate)
    print(io, "SavageDickeyEstimate(", sd.logbf, ", nse = ", sd.nse, ")")
    return nothing
end

const TRANSFORM_NAMES = (;
    identity="unbounded", log_lower="log(θ - lo)", log_upper="log(hi - θ)", logit="logit"
)

function Base.show(io::IO, ::MIME"text/plain", sd::SavageDickeyEstimate)
    print(io, "SavageDickeyEstimate: ", _header(sd))
    if sd.failure !== nothing
        print(io, "\n  log BF: NaN (failed: ", sd.failure, ")")
    else
        _print_bf(io, sd.logbf, sd.nse, 0.0)
        print(io, "\n  log prior density at θ₀:     ")
        if sd.prior === nothing
            print(io, round(sd.logprior; sigdigits=10), " (exact)")
        else
            print(io, _value_string(sd.logprior, sd.prior.nse))
        end
        print(io, "\n  log posterior density at θ₀: ")
        print(io, _value_string(sd.logposterior, sd.posterior.nse))
    end
    _print_density(io, "posterior", sd.posterior, sd.transform)
    sd.prior === nothing || _print_density(io, "prior", sd.prior, sd.transform)
    isempty(sd.flags) || print(io, "\n  flags: ", join(sd.flags, ", "))
    return nothing
end

function _print_density(io, what, d, transform)
    print(io, "\n  ", what, ": ", d.ndraws, " draws in ", d.nchains)
    print(io, d.nchains == 1 ? " chain" : " chains", ", ")
    print(io, getfield(TRANSFORM_NAMES, transform), " scale, bandwidth ")
    print(io, round(d.bandwidth; sigdigits=3))
    if isfinite(d.kish)
        kish = d.kish >= 100 ? round(Int, d.kish) : round(d.kish; sigdigits=2)
        print(io, "\n    ", kish, " effective draws under the kernel")
        print(io, ", log density at h/2 minus at 2h: ", round(d.sensitivity; sigdigits=2))
    end
    return nothing
end

"""
    savagedickey(draws, prior::UnivariateDistribution, θ0;
                 support = extrema(prior), bandwidth = :silverman, warn = true,
                 nse_limit = 0.1, kish_limit = 30, smoothing_limit = 8) -> SavageDickeyEstimate
    savagedickey(draws, prior_draws, θ0; support, bandwidth = :silverman,
                 prior_bandwidth = :silverman, kwargs...) -> SavageDickeyEstimate

The Savage-Dickey density ratio for the point null `θ = θ0` within a model `M₁`:
`BF₁₀ = p(θ₀ | M₁) / p(θ₀ | y, M₁)`, the Bayes factor of `M₁` over the model `M₀` with `θ`
fixed at `θ0`.

`draws` are posterior draws of `θ` under `M₁` on its original scale: a vector for one
chain, or a matrix of size `(draws, chains)`. Each chain needs at least 10 draws.

The first method takes the prior of `θ` under `M₁` as a continuous `UnivariateDistribution`
and uses its exact log density at `θ0`. The second takes draws from that prior, for
derived quantities whose prior has no closed form, and estimates both densities; `support`
is then required. The two NSEs combine in quadrature, which assumes that the prior draws
are independent of the posterior draws.

# Validity

The ratio equals the Bayes factor of `M₁` over `M₀` only when

- `M₀` has the same likelihood as `M₁` with `θ` fixed at `θ0`;
- the prior of the other parameters under `M₀` equals their prior under `M₁` conditional
  on `θ = θ0`;
- the prior and posterior densities of `θ` are finite and positive at `θ0`;
- both densities are continuous at `θ0`.

A density is defined only up to its values on a set of probability zero, so the ratio at a
single point is meaningful only for the continuous version. At a jump the kernel estimate
tends to the mean of the two one-sided limits, while `logpdf` of the prior may return
either side or neither, and the result is then not the Bayes factor.

The first two conditions and continuity are not checked. When they fail the result is not
the Bayes factor; bridge sampling the two models with [`bridgesampling`](@ref) and
[`bayesfactor`](@ref) is then the way to go.

# Method

The draws are mapped to the unconstrained scale: unchanged for support `(-Inf, Inf)`,
`log(θ − lo)` or `log(hi − θ)` for one finite bound, the logit of `(θ − lo)/(hi − lo)` for
two. A Gaussian kernel estimate of the density there, summed with `logsumexp`, is mapped
back with the Jacobian at `θ0`. The bandwidth on the unconstrained scale is
`h = 0.9 min(sd, IQR/1.34) n^(-1/5)` with `n` the number of draws, or the positive number
given as `bandwidth`. `prior_bandwidth` does the same for prior draws. The rule suits
densities close to normal on the unconstrained scale. It is too wide at the sharp peak of
a heavy-tailed prior: with 20000 draws from a Cauchy prior the bias at the centre was about
twice the NSE. Use the exact prior when there is one, or half the bandwidth.

The NSE of `log f̂` is `mcse(k)/mean(k)` with `kᵢ` the kernel values, from
`MCMCDiagnosticTools.mcse` on the `(draws, chains)` layout, so autocorrelation is taken
into account. It covers Monte Carlo error only. The smoothing bias is reported separately
in the result: see [`SavageDickeyEstimate`](@ref).

# Diagnostics

Each has a flag in `flags`, and a warning when `warn = true`:

| Flag | Fires when |
|:-----|:-----------|
| `:nse` | the NSE exceeds `nse_limit` |
| `:kish` | fewer than `kish_limit` effective posterior draws under the kernel; the NSE then understates the error |
| `:smoothing` | the posterior log density estimate at bandwidth `h/2` minus that at `2h` exceeds `smoothing_limit` times its NSE, and 0.05, in absolute value; the smoothing bias then likely exceeds the NSE |
| `:prior_kish`, `:prior_smoothing` | the same for the prior draws |

The thresholds must be finite and ≥ 0.

# Errors and failures

A null value on the boundary of the support or outside it is an error: the Savage-Dickey
ratio needs a null inside the support (bridge sample the two models instead). So are a
discrete prior, a prior density at `θ0` that is zero or infinite, draws on the boundary of
or outside the support, non-finite draws, draws that are constant on the unconstrained scale
(whatever the bandwidth), and a bandwidth of zero (for example from more than half of the
draws being equal) or not finite, after conversion to `Float64`. If no draw lies within 4
bandwidths of `θ0` on the unconstrained scale, the draws say nothing about the density
there: the estimate fails, with `logbf` and `nse` `NaN` and the reason in `failure`. It
fails in the same way when the NSE cannot be computed, as when all but a few draws are
equal.

```julia
using Distributions
draws = rand(Normal(0.5, 0.2), 4000)        # posterior draws of θ under M₁
sd = savagedickey(draws, Normal(0, 1), 0.0)  # prior θ ~ N(0, 1), null θ = 0
logbf(sd), nse(sd)
```
"""
function savagedickey(
    draws::AbstractVecOrMat{<:Real},
    prior::Distributions.UnivariateDistribution,
    θ0::Real;
    support::Tuple{Real,Real}=extrema(prior),
    bandwidth::Union{Symbol,Real}=:silverman,
    warn::Bool=true,
    nse_limit::Real=DEFAULT_SD_LIMITS.nse_limit,
    kish_limit::Real=DEFAULT_SD_LIMITS.kish_limit,
    smoothing_limit::Real=DEFAULT_SD_LIMITS.smoothing_limit,
)
    prior isa Distributions.ContinuousUnivariateDistribution || throw(
        ArgumentError(
            "the prior is a $(typeof(prior)), not a continuous distribution; the " *
            "Savage-Dickey ratio needs a prior density",
        ),
    )
    limits = _check_limits((; nse_limit, kish_limit, smoothing_limit))
    lo, hi, θ0 = _check_null(support, θ0)
    lp = Float64(Distributions.logpdf(prior, θ0))
    isfinite(lp) || throw(
        ArgumentError(
            "the prior log density at θ0 = $θ0 is $lp; the Savage-Dickey ratio needs a " *
            "finite, positive prior density at the null value",
        ),
    )
    post = _density_at(draws, θ0, lo, hi, bandwidth, "posterior draws")
    return _savagedickey(lp, nothing, post, θ0, lo, hi, warn, limits)
end

function savagedickey(
    draws::AbstractVecOrMat{<:Real},
    prior_draws::AbstractVecOrMat{<:Real},
    θ0::Real;
    support::Tuple{Real,Real},
    bandwidth::Union{Symbol,Real}=:silverman,
    prior_bandwidth::Union{Symbol,Real}=:silverman,
    warn::Bool=true,
    nse_limit::Real=DEFAULT_SD_LIMITS.nse_limit,
    kish_limit::Real=DEFAULT_SD_LIMITS.kish_limit,
    smoothing_limit::Real=DEFAULT_SD_LIMITS.smoothing_limit,
)
    limits = _check_limits((; nse_limit, kish_limit, smoothing_limit))
    lo, hi, θ0 = _check_null(support, θ0)
    post = _density_at(draws, θ0, lo, hi, bandwidth, "posterior draws")
    pri = _density_at(prior_draws, θ0, lo, hi, prior_bandwidth, "prior draws")
    return _savagedickey(pri.logdensity, pri, post, θ0, lo, hi, warn, limits)
end

function _savagedickey(lp, pri, post, θ0, lo, hi, warn, limits)
    failure = something(
        post.failure, pri === nothing ? nothing : pri.failure, Some(nothing)
    )
    l, se = if failure === nothing
        lp - post.logdensity, pri === nothing ? post.nse : hypot(post.nse, pri.nse)
    else
        NaN, NaN
    end
    flags, msgs = _sd_flags(failure, se, post, pri, limits)
    if warn
        for msg in msgs
            @warn msg
        end
    end
    return SavageDickeyEstimate(
        l,
        se,
        failure,
        ("alternative", "null"),
        string("θ₀ = ", θ0),
        θ0,
        (lo, hi),
        _transform_kind(lo, hi),
        failure === nothing ? lp : NaN,
        failure === nothing ? post.logdensity : NaN,
        post.summary,
        pri === nothing ? nothing : pri.summary,
        flags,
    )
end

function _sd_flags(failure, se, post, pri, limits)
    flags = Symbol[]
    msgs = String[]
    if failure !== nothing
        push!(flags, :failed)
        push!(msgs, "the Savage-Dickey estimate failed: $failure")
        return flags, msgs
    end
    if !(se <= limits.nse_limit)
        push!(flags, :nse)
        push!(
            msgs,
            "large numerical standard error: $(round(se; sigdigits=2)) > nse_limit = " *
            "$(limits.nse_limit)",
        )
    end
    for (d, prefix, what) in ((post, "", "posterior"), (pri, "prior_", "prior"))
        d === nothing && continue
        s = d.summary
        if !(s.kish >= limits.kish_limit)
            push!(flags, Symbol(prefix, "kish"))
            push!(
                msgs,
                "few $what draws near the null value: $(round(s.kish; sigdigits=3)) " *
                "effective draws under the kernel < kish_limit = $(limits.kish_limit); " *
                "the NSE understates the error",
            )
        end
        if !(abs(s.sensitivity) <= max(limits.smoothing_limit * s.nse, SMOOTHING_FLOOR))
            push!(flags, Symbol(prefix, "smoothing"))
            push!(
                msgs,
                "the $what density estimate depends on the bandwidth: log f̂(θ₀) at h/2 " *
                "minus log f̂(θ₀) at 2h is $(round(s.sensitivity; sigdigits=2)), more " *
                "than smoothing_limit = $(limits.smoothing_limit) times its NSE " *
                "$(round(s.nse; sigdigits=2)); the smoothing bias may exceed the NSE",
            )
        end
    end
    return flags, msgs
end

# Support and null value: lo < θ0 < hi, both as Float64. A finite bound outside the Float64
# range would change the transform, so it is an error.
function _check_null(support, θ0)
    lo = _float64(support[1], "the lower bound of the support")
    hi = _float64(support[2], "the upper bound of the support")
    (!isnan(lo) && !isnan(hi) && lo < hi) ||
        throw(ArgumentError("the support must be (lo, hi) with lo < hi, got $support"))
    θ = Float64(θ0)
    isfinite(θ) || throw(ArgumentError("the null value must be finite, got $θ0"))
    if θ < lo || θ > hi
        throw(
            ArgumentError(
                "the null value $θ0 is outside the support ($lo, $hi) of the parameter"
            ),
        )
    elseif θ == lo || θ == hi
        throw(
            ArgumentError(
                "the null value $θ0 is on the boundary of the support ($lo, $hi); the " *
                "Savage-Dickey ratio needs a null value inside the support. Estimate the " *
                "evidence of both models with `bridgesampling` and compare them with " *
                "`bayesfactor`",
            ),
        )
    end
    return lo, hi, θ
end

function _transform_kind(lo, hi)
    isinf(lo) && isinf(hi) && return :identity
    isinf(hi) && return :log_lower
    isinf(lo) && return :log_upper
    return :logit
end

# The unconstrained value u(θ) and log |du/dθ|.
function _unconstrain(kind, θ, lo, hi)
    kind === :identity && return θ
    kind === :log_lower && return log(θ - lo)
    kind === :log_upper && return log(hi - θ)
    return log(θ - lo) - log(hi - θ)
end

function _logjacobian(kind, θ, lo, hi)
    kind === :identity && return 0.0
    kind === :log_lower && return -log(θ - lo)
    kind === :log_upper && return -log(hi - θ)
    return log(hi - lo) - log(θ - lo) - log(hi - θ)
end

# The log density of θ at θ0 from draws: a kernel estimate on the unconstrained scale with
# the Jacobian at θ0, its NSE and the smoothing diagnostics.
function _density_at(draws, θ0, lo, hi, bandwidth, what)
    θ = if draws isa AbstractVector
        reshape(Vector{Float64}(draws), :, 1)
    else
        Matrix{Float64}(draws)
    end
    n, m = size(θ)
    (n >= 10 && m >= 1) ||
        throw(ArgumentError("each chain of $what needs at least 10 draws, got $n"))
    nbad = count(!isfinite, θ)
    nbad == 0 || throw(ArgumentError("$nbad of the $what are not finite"))
    nout = count(x -> !(lo < x < hi), θ)
    nout == 0 || throw(
        ArgumentError(
            "$nout of the $what lie on the boundary of or outside the support ($lo, $hi)",
        ),
    )
    kind = _transform_kind(lo, hi)
    U = _unconstrain.(kind, θ, lo, hi)
    nbad = count(!isfinite, U)
    nbad == 0 || throw(
        ArgumentError(
            "$nbad of the $what are too close to a bound of the support to be transformed",
        ),
    )
    u0 = _unconstrain(kind, θ0, lo, hi)
    h = _bandwidth(U, bandwidth, what)
    # The rule-of-thumb bandwidth is zero for constant draws; a given bandwidth is not.
    allequal(U) && throw(
        ArgumentError(
            "the $what are constant on the unconstrained scale; a density cannot be " *
            "estimated from them",
        ),
    )
    k = _kde(U, u0, h)
    summary(logf, nse, sensitivity, kish) =
        DensitySummary((logf, nse, h, sensitivity, kish, n * m, m))
    failure = if k.distance > FAR_BANDWIDTHS
        "the null value is $(round(k.distance; sigdigits=3)) bandwidths from the " *
        "nearest of the $what on the unconstrained scale; the draws carry no " *
        "information about the density there"
    elseif !isfinite(k.nse)
        "the numerical standard error of the density estimate from the $what is " *
        "$(k.nse): the Monte Carlo standard error of the kernel values could not be " *
        "computed, as when all but a few of the draws are equal"
    end
    if failure !== nothing
        return (; logdensity=NaN, nse=NaN, failure, summary=summary(NaN, NaN, NaN, NaN))
    end
    Δ = _kde_logf(U, u0, h / 2) - _kde_logf(U, u0, 2h)
    logf = k.logf + _logjacobian(kind, θ0, lo, hi)
    return (;
        logdensity=logf, nse=k.nse, failure=nothing, summary=summary(logf, k.nse, Δ, k.kish)
    )
end

function _bandwidth(U, bandwidth::Real, what)
    h = Float64(bandwidth)
    (isfinite(h) && h > 0) || throw(
        ArgumentError(
            "the bandwidth must be positive and finite as Float64, got $bandwidth"
        ),
    )
    return h
end

function _bandwidth(U, bandwidth::Symbol, what)
    bandwidth === :silverman || throw(
        ArgumentError("the bandwidth must be :silverman or a number, got :$bandwidth")
    )
    u = vec(U)
    q1, q3 = Statistics.quantile(u, (0.25, 0.75))
    h = 0.9 * min(Statistics.std(u), (q3 - q1) / 1.34) * length(u)^(-1 / 5)
    h > 0 || throw(
        ArgumentError(
            "the bandwidth for the $what is zero: on the unconstrained scale they are " *
            "constant, or more than half of them are equal. Pass a positive `bandwidth`",
        ),
    )
    return h
end

# Log kernel values and the log of the Gaussian kernel estimate of the density of u at u0
# with bandwidth h.
function _kde_logk(U::Matrix{Float64}, u0, h)
    lk = @. -((U - u0) / h)^2 / 2
    return lk, logsumexp(lk) - log(length(lk)) - log(h) - log(2π) / 2
end

_kde_logf(U, u0, h) = last(_kde_logk(U, u0, h))

# The kernel estimate with its NSE, Kish number and the distance of u0 from the nearest
# draw in bandwidths. The NSE is mcse(k)/mean(k) with k the kernel values, scaled by their
# largest value, which cancels; so do 1/h, 1/√(2π) and the Jacobian.
function _kde(U::Matrix{Float64}, u0, h)
    lk, logf = _kde_logk(U, u0, h)
    lmax = maximum(lk)
    k = exp.(lk .- lmax)
    kish = sum(k)^2 / sum(abs2, k)
    se = if allequal(k)
        0.0
    else
        MCMCDiagnosticTools.mcse(k; kind=Statistics.mean) / mean(k)
    end
    return (; logf, nse=se, kish, distance=sqrt(-2 * lmax))
end
