"""
    AbstractBayesFactor

Supertype of Bayes factors. A subtype implements [`logbf`](@ref), [`nse`](@ref) and
`inv`, and has the fields `models`, the names of the two models compared (numerator
first), and `label`, a description of the comparison (possibly empty).
"""
abstract type AbstractBayesFactor end

"""
    logbf(bf::AbstractBayesFactor) -> Float64

The log Bayes factor: the evidence for the first model in `bf.models` over the second, on
the natural log scale. `NaN` marks a failed estimate.
"""
function logbf end

"""
    BayesFactor <: AbstractBayesFactor

A log Bayes factor with its errors. [`bayesfactor`](@ref) returns one.

Fields:

- `logbf`: the log Bayes factor of `models[1]` over `models[2]`.
- `nse`: the numerical standard error of `logbf`, Monte Carlo error only, on the log
  scale. `0.0` when no Monte Carlo estimate is involved.
- `abserr`: an estimate of the deterministic error of `logbf` on the log scale, such as the
  error of a quadrature. It is never added to `nse`.
- `models`: the names of the two models, numerator first.
- `label`: what was computed, for example the test and its prior scale. May be empty.
- `flags`: the diagnostic flags of the two evidence estimates, a tuple of two
  `Vector{Symbol}` in the order of `models`. Empty for an evidence that records none, such
  as a [`LogEvidence`](@ref), and for the default tests.

Use [`logbf`](@ref) and [`nse`](@ref) for the first two. `inv(bf)` swaps the models and
their flags and negates the log Bayes factor; the errors are unchanged.

`show` prints the log Bayes factor ± NSE and the Bayes factor with the interval
`exp(logbf ± 1.96 nse)`, which covers numerical error only. A Bayes factor outside the
`Float64` range is printed as a power of ten. A model whose estimate has flags gets a line
`flags (name): ...`. The one-line form, as in an array, names the models.

# Construction

Estimators in this package build values with

    BayesFactor(logbf; nse = 0.0, abserr = 0.0, models = ("alternative", "null"),
                label = "", flags = (Symbol[], Symbol[]))

or the positional form `BayesFactor(logbf, nse, abserr, models, label)`, which has no
flags. `logbf` may be infinite but not `NaN`, and a finite `logbf` outside the `Float64`
range is an error. `nse` must be finite and ≥ 0; `abserr` must be ≥ 0. The flags are
copied.
"""
struct BayesFactor <: AbstractBayesFactor
    logbf::Float64
    nse::Float64
    abserr::Float64
    models::Tuple{String,String}
    label::String
    flags::Tuple{Vector{Symbol},Vector{Symbol}}
    function BayesFactor(
        logbf::Real,
        nse::Real,
        abserr::Real,
        models::Tuple{AbstractString,AbstractString},
        label::AbstractString,
        flags::Tuple{AbstractVector{Symbol},AbstractVector{Symbol}}=(Symbol[], Symbol[]),
    )
        l = _float64(logbf, "the log Bayes factor")
        se = Float64(nse)
        err = Float64(abserr)
        isnan(l) && throw(ArgumentError("the log Bayes factor is NaN"))
        (isfinite(se) && se >= 0) || throw(
            ArgumentError("the numerical standard error must be finite and ≥ 0, got $nse"),
        )
        err >= 0 || throw(ArgumentError("the deterministic error must be ≥ 0, got $abserr"))
        return new(
            l,
            se,
            err,
            (String(models[1]), String(models[2])),
            String(label),
            (collect(Symbol, flags[1]), collect(Symbol, flags[2])),
        )
    end
end

function BayesFactor(
    logbf::Real;
    nse::Real=0.0,
    abserr::Real=0.0,
    models::Tuple{AbstractString,AbstractString}=("alternative", "null"),
    label::AbstractString="",
    flags::Tuple{AbstractVector{Symbol},AbstractVector{Symbol}}=(Symbol[], Symbol[]),
)
    return BayesFactor(logbf, nse, abserr, models, label, flags)
end

logbf(bf::BayesFactor) = bf.logbf
nse(bf::BayesFactor) = bf.nse
function Base.inv(bf::BayesFactor)
    return BayesFactor(
        -bf.logbf, bf.nse, bf.abserr, reverse(bf.models), bf.label, reverse(bf.flags)
    )
end

# Equality by value, as before the flags (vectors) were added.
function Base.:(==)(a::BayesFactor, b::BayesFactor)
    return all(i -> isequal(getfield(a, i), getfield(b, i)), 1:fieldcount(BayesFactor))
end
function Base.hash(bf::BayesFactor, h::UInt)
    return hash(
        ntuple(i -> getfield(bf, i), fieldcount(BayesFactor)), hash(:BayesFactor, h)
    )
end

function Base.show(io::IO, bf::BayesFactor)
    print(io, "BayesFactor(", bf.logbf, ", nse = ", bf.nse)
    bf.abserr > 0 && print(io, ", abserr = ", bf.abserr)
    print(io, ", models = ", bf.models, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", bf::BayesFactor)
    print(io, "BayesFactor: ", _header(bf))
    _print_bf(io, bf.logbf, bf.nse, bf.abserr)
    for (name, f) in zip(bf.models, bf.flags)
        isempty(f) || print(io, "\n  flags (", name, "): ", join(f, ", "))
    end
    return nothing
end

function _header(bf)
    h = string(bf.models[1], " over ", bf.models[2])
    isempty(bf.label) || (h *= string(" (", bf.label, ")"))
    return h
end

# The log BF and BF lines, and the deterministic error when there is one.
function _print_bf(io, l, se, abserr)
    print(io, "\n  log BF: ", _logbf_string(l, se, abserr))
    print(io, "\n  BF:     ", _exp_string(l, _bf_digits(se, abserr)))
    if se > 0 && isfinite(se) && isfinite(l)
        lo = _exp_string(l - 1.96 * se, _bf_digits(se, abserr))
        hi = _exp_string(l + 1.96 * se, _bf_digits(se, abserr))
        print(io, " (", lo, " to ", hi, ", 95% numerical error)")
    end
    abserr > 0 &&
        print(io, "\n  deterministic error: ", round(abserr; sigdigits=2), " (log scale)")
    return nothing
end

function _logbf_string(l, se, abserr)
    se > 0 && return _value_string(l, se)
    isfinite(l) || return string(l)
    if abserr > 0 && isfinite(abserr)
        # Enough digits to show the error, but at most 6 significant digits, or 2 decimals
        # when the integer part is longer than 4 digits.
        intdigits = floor(Int, log10(abs(l) + eps())) + 1
        digits = intdigits - floor(Int, log10(abserr)) + 1
        return string(round(l; sigdigits=clamp(digits, 2, max(6, intdigits + 2))))
    end
    return string(round(l; sigdigits=10))
end

# Significant digits for the Bayes factor: enough to show the error, at most 6.
function _bf_digits(se, abserr)
    err = max(1.96 * se, abserr)
    (err > 0 && isfinite(err)) || return 6
    return clamp(1 - floor(Int, log10(err)), 2, 6)
end

# exp(x) with `digits` significant digits. Outside the Float64 range, a power of ten:
# mantissa and exponent from x / log(10), so the value is never lost.
function _exp_string(x, digits)
    isnan(x) && return "NaN"
    x == Inf && return "Inf"
    x == -Inf && return "0.0"
    abs(x) < 700 && return string(round(exp(x); sigdigits=digits))
    e = x / log(10)
    # Beyond this the fractional part of e, hence the mantissa, is not resolved.
    abs(e) >= 1e10 && return string("10^", round(e; sigdigits=digits))
    k = floor(e)
    m = round(exp10(e - k); sigdigits=min(digits, 4))
    if m >= 10
        m = round(m / 10; sigdigits=min(digits, 4))
        k += 1
    end
    return string(m, "e", Int(k))
end

"""
    bayesfactor(e1::AbstractEvidence, e2::AbstractEvidence;
                models = ("first", "second"), warn = true) -> BayesFactor

The Bayes factor of the model behind `e1` over the model behind `e2`:
`log BF₁₂ = ℓ̂₁ − ℓ̂₂`, with numerical standard error `√(nse₁² + nse₂²)`.

The error formula assumes that the two estimates are independent, which holds when each
comes from its own posterior draws and its own proposal draws. Estimates that share
draws can be correlated, and then the NSE is wrong in either direction.

A failed estimate (log evidence `NaN`) is an error that gives the reason, and so is an NSE
that is `NaN` or infinite. `models` names the two models for printing.

The diagnostic flags of each estimate (the `flags` field of a [`BridgeEstimate`](@ref))
are carried into the result's `flags`, and printed with it. With `warn = true`, one warning
names the models whose estimates have flags.

```jldoctest
julia> bf = bayesfactor(LogEvidence(-10.0, 0.03), LogEvidence(-12.5, 0.04));

julia> logbf(bf), nse(bf)
(2.5, 0.05)
```
"""
function bayesfactor(
    e1::AbstractEvidence,
    e2::AbstractEvidence;
    models::Tuple{AbstractString,AbstractString}=("first", "second"),
    warn::Bool=true,
)
    _check_evidence(e1, "the first evidence estimate")
    _check_evidence(e2, "the second evidence estimate")
    l = logevidence(e1) - logevidence(e2)
    isnan(l) && throw(
        ArgumentError(
            "both log evidences are $(logevidence(e1)); the Bayes factor is undefined"
        ),
    )
    flags = (_evidence_flags(e1), _evidence_flags(e2))
    warn && _warn_flags(models, flags)
    return BayesFactor(l, hypot(nse(e1), nse(e2)), 0.0, models, "", flags)
end

# The reason an estimate failed, when it records one.
_failure(::AbstractEvidence) = nothing
_failure(e::BridgeEstimate) = e.failure

# The diagnostic flags of an estimate, a new vector; none for an evidence that records none.
_evidence_flags(::AbstractEvidence) = Symbol[]
_evidence_flags(e::BridgeEstimate) = copy(e.flags)

# One warning naming the models whose estimates have flags, and the flags.
function _warn_flags(names, flags)
    parts = [
        string(n, " (", join(f, ", "), ")") for (n, f) in zip(names, flags) if !isempty(f)
    ]
    isempty(parts) || @warn "evidence estimates with diagnostic flags: " * join(parts, "; ")
    return nothing
end

function _check_evidence(e, what)
    if isnan(logevidence(e))
        reason = _failure(e)
        throw(
            ArgumentError(
                "$what failed: " * (reason === nothing ? "its log evidence is NaN" : reason)
            ),
        )
    end
    logevidence(e) == Inf &&
        throw(ArgumentError("$what has log evidence +Inf, which is not a valid value"))
    se = nse(e)
    (isfinite(se) && se >= 0) || throw(
        ArgumentError("$what has numerical standard error $se; it must be finite and ≥ 0"),
    )
    return nothing
end

"""
    ModelProbabilities

Posterior model probabilities with their numerical standard errors, the result of
[`posterior_probabilities`](@ref).

`p[:name]` or `p[i]` gives the posterior probability of a model, by name or by position in
the order the models were given. `keys(p)` lists the names, and `haskey(p, :name)`,
`values(p)` and `pairs(p)` work as for the named tuple of probabilities. The fields are
named tuples in that order, so `p.nse.name` and `p.nse[i]` both work:

- `probabilities`: posterior probabilities;
- `nse`: their numerical standard errors, first-order (delta method);
- `prior`: the prior probabilities, normalised;
- `logevidence`, `logevidence_nse`: the log evidences and their NSEs that went in;
- `flags`: the diagnostic flags of each evidence estimate, a `Vector{Symbol}` per model,
  empty for an evidence that records none.

`show` adds the flags of a model to its line when it has any.
"""
struct ModelProbabilities{T<:NamedTuple,F<:NamedTuple}
    probabilities::T
    nse::T
    prior::T
    logevidence::T
    logevidence_nse::T
    flags::F
end

Base.getindex(p::ModelProbabilities, i::Integer) = p.probabilities[i]
function Base.getindex(p::ModelProbabilities, name::Symbol)
    haskey(p.probabilities, name) || throw(KeyError(name))
    return p.probabilities[name]
end
Base.keys(p::ModelProbabilities) = keys(p.probabilities)
Base.length(p::ModelProbabilities) = length(p.probabilities)
Base.haskey(p::ModelProbabilities, k::Union{Integer,Symbol}) = haskey(p.probabilities, k)
Base.values(p::ModelProbabilities) = values(p.probabilities)
Base.pairs(p::ModelProbabilities) = pairs(p.probabilities)

# Equality by value, as before the flags (vectors) were added.
function Base.:(==)(a::ModelProbabilities, b::ModelProbabilities)
    return all(i -> isequal(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end
function Base.hash(p::ModelProbabilities, h::UInt)
    return hash(
        ntuple(i -> getfield(p, i), fieldcount(typeof(p))), hash(:ModelProbabilities, h)
    )
end

function Base.show(io::IO, p::ModelProbabilities)
    print(io, "ModelProbabilities(", p.probabilities, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::ModelProbabilities)
    print(io, "ModelProbabilities")
    width = maximum(k -> textwidth(string(k)), keys(p)) + 1
    uniform = allequal(values(p.prior))
    uniform && print(io, " (uniform prior)")
    for k in keys(p)
        print(io, "\n  ", rpad(string(k, ":"), width), " ")
        print(io, _value_string(p.probabilities[k], p.nse[k]))
        uniform || print(io, ", prior ", round(p.prior[k]; sigdigits=4))
        isempty(p.flags[k]) || print(io, ", flags: ", join(p.flags[k], ", "))
    end
    return nothing
end

"""
    posterior_probabilities(es::NamedTuple; prior = nothing,
                            warn = true) -> ModelProbabilities

Posterior model probabilities from log evidences: `pₖ = softmax(ℓ̂ₖ + log πₖ)`, computed in
log space, so a common shift of every log evidence changes nothing.

`es` maps model names to [`AbstractEvidence`](@ref) values, for example
`(; alt = e1, null = e0)`. `prior` is `nothing` for equal prior probabilities, a named
tuple with the same names (in any order), or a vector or tuple in the order of `es`. The
prior weights must be positive and finite; they are normalised to sum to one, so
`(; alt = 1, null = 3)` means prior odds 1:3.

The numerical standard errors come from the first-order delta method,

    Var(pₖ) = pₖ² [(1 − pₖ)² nseₖ² + Σ_{j≠k} pⱼ² nseⱼ²],

which assumes independent evidence estimates (each from its own posterior and proposal
draws) and small NSEs. A warning is emitted when any NSE exceeds 0.5, where the linear
approximation is poor.

The diagnostic flags of each estimate (the `flags` field of a [`BridgeEstimate`](@ref))
are carried into the result's `flags`, and a warning names the models whose estimates
have flags. `warn = false` silences both warnings.

A failed estimate (log evidence `NaN`) is an error that gives the reason, and so is an NSE
that is `NaN` or infinite. See [`ModelProbabilities`](@ref) for access to the result.

```jldoctest
julia> p = posterior_probabilities((; a = LogEvidence(-1.0), b = LogEvidence(-1.0 - log(3))));

julia> round(p[:a]; digits = 12), round(p[2]; digits = 12)
(0.75, 0.25)
```
"""
function posterior_probabilities(es::NamedTuple; prior=nothing, warn::Bool=true)
    isempty(es) && throw(ArgumentError("no models given"))
    names = keys(es)
    for k in names
        es[k] isa AbstractEvidence || throw(
            ArgumentError(
                "model $k is a $(typeof(es[k])), not an AbstractEvidence; wrap a number " *
                "in LogEvidence",
            ),
        )
        _check_evidence(es[k], "the estimate for model $k")
    end
    ℓ = Float64[logevidence(e) for e in es]
    σ = Float64[nse(e) for e in es]
    all(==(-Inf), ℓ) && throw(
        ArgumentError("every model has log evidence -Inf; the probabilities are undefined"),
    )
    π, logπ = _prior_probabilities(_prior_weights(prior, names))
    # Centred before the log prior weights are added, so that no precision is lost to
    # log evidences of large magnitude.
    x = (ℓ .- maximum(ℓ)) .+ logπ
    logp = x .- logsumexp(x)
    p = exp.(logp)
    se = map(eachindex(p)) do k
        rest = 0.0      # 1 − pₖ, summed from the others for accuracy when pₖ ≈ 1
        terms = zeros(length(p))
        for j in eachindex(p)
            j == k && continue
            rest += p[j]
            terms[j] = p[j] * σ[j]
        end
        terms[k] = rest * σ[k]
        # The norm is computed with scaling, so the squares cannot underflow.
        return p[k] * LinearAlgebra.norm(terms)
    end
    flags = map(_evidence_flags, es)
    if warn && any(>(0.5), σ)
        @warn "an NSE exceeds 0.5 (largest $(round(maximum(σ); sigdigits=2))): the " *
            "delta-method standard errors of the probabilities are unreliable"
    end
    warn && _warn_flags(names, values(flags))
    nt(v) = NamedTuple{names}(Tuple(v))
    return ModelProbabilities(nt(p), nt(se), nt(π), nt(ℓ), nt(σ), flags)
end

# Prior probabilities and their logs from positive, finite weights. The weights are divided
# by their largest value when their sum overflows. The logs come from the logs of the
# weights when a probability is below the normal Float64 range, so that a tiny prior
# probability is not lost to underflow.
function _prior_probabilities(w)
    s = sum(w)
    π = if isfinite(s)
        w ./ s
    else
        wn = w ./ maximum(w)
        wn ./ sum(wn)
    end
    all(>=(floatmin(Float64)), π) && return π, log.(π)
    logw = log.(w)
    return π, logw .- logsumexp(logw)
end

function _prior_weights(::Nothing, names)
    return ones(length(names))
end

function _prior_weights(prior::NamedTuple, names)
    (length(prior) == length(names) && all(k -> haskey(prior, k), names)) || throw(
        ArgumentError(
            "the prior has names $(keys(prior)), the models have names $names; they " *
            "must be the same",
        ),
    )
    return _prior_weights([prior[k] for k in names], names)
end

function _prior_weights(prior::Union{AbstractVector,Tuple}, names)
    length(prior) == length(names) || throw(
        DimensionMismatch(
            "the prior has $(length(prior)) weights for $(length(names)) models"
        ),
    )
    all(x -> x isa Real, prior) ||
        throw(ArgumentError("the prior weights must be real numbers"))
    w = Float64[x for x in prior]
    all(x -> isfinite(x) && x > 0, w) || throw(
        ArgumentError("the prior weights must be positive and finite as Float64, got $w"),
    )
    return w
end

function _prior_weights(prior, names)
    return throw(
        ArgumentError(
            "`prior` must be nothing, a named tuple, or a vector or tuple of weights, " *
            "got a $(typeof(prior))",
        ),
    )
end
