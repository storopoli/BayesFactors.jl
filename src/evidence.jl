"""
    AbstractEvidence

Supertype of log marginal likelihood (log evidence) estimates.

A subtype implements [`logevidence`](@ref) and [`nse`](@ref). The Monte Carlo error is
carried on the log scale.
"""
abstract type AbstractEvidence end

"""
    logevidence(e::AbstractEvidence) -> Float64

The estimated log marginal likelihood. `NaN` marks a failed estimate.
"""
function logevidence end

"""
    nse(e::AbstractEvidence) -> Float64
    nse(bf::AbstractBayesFactor) -> Float64

The numerical standard error of [`logevidence(e)`](@ref logevidence): the estimated Monte
Carlo standard deviation of the log evidence. It is `0.0` for an exact value.

For a Bayes factor, the same for [`logbf(bf)`](@ref logbf). It never includes deterministic
error such as that of a quadrature.
"""
function nse end

"""
    LogEvidence(value, nse = 0.0)

A log evidence given directly: an analytic value, or an estimate from another method with
its numerical standard error `nse` on the log scale.

```jldoctest
julia> e = LogEvidence(-3.5, 0.01);

julia> logevidence(e), nse(e)
(-3.5, 0.01)
```
"""
struct LogEvidence <: AbstractEvidence
    value::Float64
    nse::Float64
    function LogEvidence(value::Real, nse::Real=0.0)
        (nse >= 0 || isnan(nse)) ||
            throw(ArgumentError("the numerical standard error must be ≥ 0, got $nse"))
        return new(Float64(value), Float64(nse))
    end
end

logevidence(e::LogEvidence) = e.value
nse(e::LogEvidence) = e.nse

function Base.show(io::IO, e::LogEvidence)
    print(io, "LogEvidence(", e.value, ", ", e.nse, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::LogEvidence)
    print(io, "LogEvidence\n  log evidence: ", _value_string(e.value, e.nse))
    return nothing
end

# The value rounded to the decade of the NSE's second significant digit, then the NSE.
function _value_string(value, se)
    isfinite(value) || return string(value)
    if se > 0 && isfinite(se)
        digits = floor(Int, log10(abs(value) + eps())) - floor(Int, log10(se)) + 2
        v = round(value; sigdigits=clamp(digits, 2, 15))
        return string(v, " ± ", round(se; sigdigits=2), " (NSE)")
    else
        return string(round(value; sigdigits=10), " ± ", se, " (NSE)")
    end
end
