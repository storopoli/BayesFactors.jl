module BayesFactorsFlexiChainsExt

using BayesFactors: BayesFactors, bridgesampling
using Distributions: Distributions
using DynamicPPL:
    DynamicPPL,
    Model,
    VarName,
    OnlyAccsVarInfo,
    VectorValueAccumulator,
    PriorDistributionAccumulator,
    RawValueAccumulator,
    VectorParamAccumulator,
    LogPriorAccumulator,
    LogJacobianAccumulator,
    LogLikelihoodAccumulator,
    AbstractInitStrategy,
    InitFromParams,
    InitFromVector,
    LinkAll,
    LogDensityFunction,
    init!!,
    getlogjoint,
    getlogjoint_internal,
    get_vector_params,
    get_priors,
    get_raw_values,
    get_internal_value,
    get_transform,
    NoTransform,
    TransformedValue,
    requires_threadsafe,
    subsumes
using FlexiChains: FlexiChains, FlexiChain
using LogDensityProblems: LogDensityProblems
using Random: Random, AbstractRNG

# Tolerance for comparing log densities that should agree to rounding: the recomputed
# constrained log joint against the chain's stored `logjoint`, and the
# `LogDensityFunction` against the values recorded while extracting. Relative `RTOL`,
# capped at `ATOL_MAX` log units, so that a large log joint (many observations, or a
# constant added with `@addlogprob!`) cannot hide a discrepancy of whole log units.
const RTOL = 1e-8
const ATOL_MAX = 1e-4
_tolerance(s) = min(RTOL * max(1, abs(s)), ATOL_MAX)

# Draws on which the `LogDensityFunction` is compared with the recorded log densities.
const NSPOT = 10

function BayesFactors.bridgesampling(model::Model, chain; kwargs...)
    return bridgesampling(Random.default_rng(), model, chain; kwargs...)
end

function BayesFactors.bridgesampling(
    rng::AbstractRNG, model::Model, chain::FlexiChain{<:VarName}; kwargs...
)
    _reject_logdensities(kwargs)
    (; ldf, checked, θ, lp) = _extract(model, chain)
    _spot_check(ldf, θ, lp)
    return bridgesampling(rng, checked, θ; logdensities=lp, kwargs...)
end

# FlexiChains 0.7 keys `VNChain` by its own `VarName` type. `InitFromParams` exists only
# for chains keyed by DynamicPPL's `VarName`, so convert back. Under FlexiChains 0.6,
# `VNChain` is already covered by the method above.
if !(FlexiChains.VNChain <: FlexiChain{<:VarName})
    function BayesFactors.bridgesampling(
        rng::AbstractRNG, model::Model, chain::FlexiChains.VNChain; kwargs...
    )
        _reject_logdensities(kwargs)
        return bridgesampling(rng, model, FlexiChains.downgrade(chain); kwargs...)
    end
end

# The keywords are passed on to the core method, after `logdensities = lp`; a caller's
# `logdensities` would replace the recomputed values after every check has run.
function _reject_logdensities(kwargs)
    haskey(kwargs, :logdensities) && throw(
        ArgumentError(
            "bridgesampling(model, chain) does not accept the keyword `logdensities`. " *
            "It recomputes the log density of every draw on the unconstrained scale, " *
            "log-Jacobian included; the `logjoint` stored in the chain is on the " *
            "constrained scale without the log-Jacobian, and would give a wrong log " *
            "evidence. Leave the keyword out, or call bridgesampling(ℓ, draws; " *
            "logdensities) with a log density and unconstrained draws.",
        ),
    )
    return nothing
end

function BayesFactors.bridgesampling(rng::AbstractRNG, model::Model, chain; kwargs...)
    _reject_logdensities(kwargs)
    return throw(
        ArgumentError(
            "bridgesampling(model, chain) needs a FlexiChains chain keyed by VarName, " *
            "which is what Turing's `sample` returns by default; got a " *
            "$(typeof(chain).name.name). Sample again without `chain_type`, or call " *
            "bridgesampling(ℓ, draws) with a log density and an array of unconstrained " *
            "draws.",
        ),
    )
end

# A model and an array of draws: the core method would fail on `capabilities`.
function BayesFactors.bridgesampling(model::Model, draws::AbstractArray{<:Real}; kwargs...)
    return bridgesampling(Random.default_rng(), model, draws; kwargs...)
end
function BayesFactors.bridgesampling(
    ::AbstractRNG, ::Model, ::AbstractArray{<:Real}; kwargs...
)
    return throw(
        ArgumentError(
            "a DynamicPPL model is not a log density: pass the chain sampled from it, " *
            "as bridgesampling(model, chain)",
        ),
    )
end

# Reads the values of draw `iter` of chain `chain` from `inner`, an `InitFromParams` on
# the chain with no fallback, and turns a variable that the chain lacks, or a stored
# `missing`, into an error that names the variable.
struct FromChain{S<:AbstractInitStrategy} <: AbstractInitStrategy
    inner::S
    iter::Int
    chain::Int
end

function FromChain(chain::FlexiChain, i::Int, j::Int)
    return FromChain(InitFromParams(chain, i, j, nothing), i, j)
end

function DynamicPPL.init(
    rng::AbstractRNG, vn::VarName, dist::Distributions.Distribution, s::FromChain
)
    tv = try
        DynamicPPL.init(rng, vn, dist, s.inner)
    catch e
        e isa ErrorException || rethrow()
        throw(
            ArgumentError(
                "the model's variable `$vn` has no value in the chain at draw " *
                "$(s.iter) of chain $(s.chain) ($(e.msg)): the chain was not sampled " *
                "from this model. Pass the model that produced the chain, with the same " *
                "data and the same conditioned and fixed variables.",
            ),
        )
    end
    x = get_internal_value(tv)
    _hasmissing(x) && throw(
        ArgumentError(
            "the chain stores `missing` for the variable `$vn` at draw $(s.iter) of " *
            "chain $(s.chain). Every draw needs a value for every parameter of the model.",
        ),
    )
    # Values read from a chain are never transformed.
    T = _valuetype(dist)
    return if T === Any
        tv
    else
        TransformedValue(convert(T, x)::T, get_transform(tv)::NoTransform)
    end
end

_hasmissing(x) = x === missing
_hasmissing(x::AbstractArray) = any(_hasmissing, x)

# A FlexiChain stores its values as `Matrix{<:Any}`, so their type is not inferred, and the
# rest of the model then runs with dynamic dispatch: about 12 times slower on a model with
# 300 observations in a loop. A type inferred from the distribution alone restores
# inference for continuous scalars and vectors; other values pass through unchanged. The
# type is at least `Float64`: a prior with `Float32` parameters must not round the chain's
# `Float64` draws.
_valuetype(d::Distributions.ContinuousUnivariateDistribution) = _floattype(d)
function _valuetype(d::Distributions.ContinuousMultivariateDistribution)
    return Vector{_floattype(d)}
end
_valuetype(::Distributions.Distribution) = Any
_floattype(d) = promote_type(Float64, float(eltype(d)))

function _extract(model::Model, chain::FlexiChain)
    requires_threadsafe(model) && throw(
        ArgumentError(
            "the model is marked for thread-safe evaluation (`setthreadsafe`), which " *
            "bridgesampling does not support. Keep tilde statements out of threaded " *
            "loops (a log likelihood computed in parallel can be added with " *
            "`@addlogprob!` outside the loop) and pass `setthreadsafe(model, false)`.",
        ),
    )
    niters, nchains = size(chain)
    niters > 0 && nchains > 0 || throw(
        ArgumentError(
            "the chain has no draws ($niters iterations in $nchains chains); " *
            "bridgesampling needs posterior draws.",
        ),
    )

    # Layout, priors and variable names from the first draw. No draw from the prior and
    # no use of the global RNG.
    v0 = OnlyAccsVarInfo(
        VectorValueAccumulator(), PriorDistributionAccumulator(), RawValueAccumulator(true)
    )
    _, v0 = init!!(model, v0, FromChain(chain, 1, 1), LinkAll())

    discrete = [
        vn for (vn, d) in pairs(get_priors(v0)) if
        d isa Distributions.Distribution{<:Any,Distributions.Discrete}
    ]
    isempty(discrete) || throw(
        ArgumentError(
            "the model has discrete latent variables $(join(discrete, ", ")), and bridge " *
            "sampling needs every parameter to be continuous. Sum them out of the " *
            "model, or condition on them.",
        ),
    )

    # Variables in the chain that the model does not have, `:=` quantities included.
    raw = get_raw_values(v0)
    names = collect(keys(raw))
    extra = [
        vn for vn in FlexiChains.parameters(chain) if
        !any(m -> subsumes(vn, m) || subsumes(m, vn), names)
    ]
    isempty(extra) || throw(
        ArgumentError(
            "the chain has variables $(join(extra, ", ")) that the model does not have " *
            "at the first draw: either the chain was not sampled from this model, or " *
            "the model's set of variables depends on its parameter values, which " *
            "bridgesampling does not support.",
        ),
    )
    _check_sizes(chain, raw, collect(keys(get_priors(v0))))

    ldf = LogDensityFunction(model, getlogjoint_internal, v0)
    d = LogDensityProblems.dimension(ldf)
    vi0 = OnlyAccsVarInfo(
        LogPriorAccumulator(),
        LogJacobianAccumulator(),
        LogLikelihoodAccumulator(),
        VectorParamAccumulator(ldf),
    )

    stored = _stored_logjoint(chain)
    θ = Array{Float64,3}(undef, niters, nchains, d)
    lp = Matrix{Float64}(undef, niters, nchains)
    mismatch = 0
    worst = (0.0, 0, 0, NaN, NaN)
    for j in 1:nchains, i in 1:niters
        vi = _evaluate(model, vi0, FromChain(chain, i, j), (i, j))
        # `get_vector_params` returns the accumulator's own buffer: copy it.
        θ[i, j, :] .= _vector_params(vi, (i, j))
        lp[i, j] = getlogjoint_internal(vi)
        stored === nothing && continue
        s = stored[i, j]
        s === missing && continue
        r = getlogjoint(vi)
        δ = abs(r - s)
        if !(δ <= _tolerance(s))
            mismatch += 1
            (isnan(δ) || δ > worst[1]) && (worst = (δ, i, j, r, s))
        end
    end
    mismatch == 0 || throw(
        ArgumentError(
            "the log joint recomputed from the model differs from the `logjoint` stored " *
            "in the chain at $mismatch of $(niters * nchains) draws (at draw " *
            "$(worst[2]) of chain $(worst[3]): $(worst[4]) against $(worst[5])). The " *
            "model or the data differ from those that produced the chain.",
        ),
    )
    checked = CheckedLogDensity(ldf, model, vi0)
    return (; ldf, checked, θ, lp)
end

# The chain's stored `logjoint`, or `nothing`. A stored value that is not finite cannot be
# compared (`Inf <= Inf` holds) and no posterior draw has one: an error.
function _stored_logjoint(chain::FlexiChain)
    key = FlexiChains.Extra(:logjoint)
    haskey(chain, key) || return nothing
    stored = parent(chain[key])
    for j in axes(stored, 2), i in axes(stored, 1)
        s = stored[i, j]
        if s !== missing && !isfinite(s)
            throw(
                ArgumentError(
                    "the chain stores the `logjoint` $s at draw $i of chain $j. A draw of " *
                    "the posterior has a finite log joint, so the stored log " *
                    "probabilities are invalid.",
                ),
            )
        end
    end
    return stored
end

# A chain key that subsumes parameters of the model (`x` for `x[1]` and `x[2]`) must hold
# as many values as the model reads through it, at every draw. Otherwise the model ignores
# the rest (a chain with a two-element `x` for a model that uses only `x[1]`), or the size
# of a variable changes between draws. `params` are the model's tilde variables at the
# first draw, `raw` their values. Values other than real numbers and real arrays (a
# `Cholesky`) are not checked.
function _check_sizes(chain, raw, params)
    for vn in FlexiChains.parameters(chain)
        used = filter(m -> subsumes(vn, m), params)
        isempty(used) && continue
        counts = map(m -> _nvalues(raw[m]), used)
        any(isnothing, counts) && continue
        expected = sum(counts)
        vals = parent(chain[FlexiChains.Parameter(vn)])
        for j in axes(vals, 2), i in axes(vals, 1)
            n = _nvalues(vals[i, j])
            (n === nothing || n == expected) && continue
            throw(
                ArgumentError(
                    "the chain stores $n values for `$vn` at draw $i of chain $j, and the " *
                    "model reads $expected at the first draw ($(join(used, ", "))). " *
                    "Either the chain was not sampled from this model, or the size of a " *
                    "variable depends on the parameter values, which bridgesampling does " *
                    "not support.",
                ),
            )
        end
    end
    return nothing
end

_nvalues(::Real) = 1
_nvalues(x::AbstractArray) = eltype(x) <: Union{Missing,Real} ? length(x) : nothing
_nvalues(_) = nothing

# Errors that mean the model has other variables, or other sizes, than at the draw the
# `LogDensityFunction` was built from. `at` is `(iter, chain)`, or `nothing` for a proposal
# draw.
function _evaluate(model, vi0, strategy, at)
    _, vi = try
        init!!(model, vi0, strategy, LinkAll())
    catch e
        if e isa KeyError && e.key isa VarName
            throw(_structure_error("the model has the variable `$(e.key)` $(_where(at))"))
        elseif e isa DimensionMismatch
            throw(_size_error(e, at))
        end
        rethrow()
    end
    return vi
end

# A distribution of the model that does not fit the size of a value: at a posterior draw,
# whose sizes `_check_sizes` found the same at every draw, the value in the chain; at a
# proposal draw, a distribution whose size depends on the parameter values.
function _size_error(e::DimensionMismatch, at::Tuple)
    return ArgumentError(
        "a value in the chain $(_where(at)) does not have the size that the model " *
        "expects ($(e.msg)): either the chain was not sampled from this model, or the " *
        "size of a variable depends on the parameter values, which bridgesampling does " *
        "not support.",
    )
end
function _size_error(e::DimensionMismatch, ::Nothing)
    return _structure_error(
        "a variable of the model has another size $(_where(nothing)) ($(e.msg))"
    )
end

function _vector_params(vi, at)
    return try
        get_vector_params(vi)
    catch e
        e isa ArgumentError || rethrow()
        throw(_structure_error("some variables of the model are absent $(_where(at))"))
    end
end

_where(at::Tuple) = "at draw $(at[1]) of chain $(at[2])"
_where(::Nothing) = "at a proposal draw"

function _structure_error(what)
    return ArgumentError(
        "$what, unlike at the first draw of the chain. bridgesampling needs a model " *
        "with the same variables at every parameter value.",
    )
end

# The log density passed to the evidence layer: the `LogDensityFunction`, evaluated so
# that a parameter vector at which the model skips a variable is an error instead of a
# silently wrong value (DynamicPPL documents that a `LogDensityFunction` cannot tell).
struct CheckedLogDensity{L,M,V}
    ldf::L
    model::M
    vi0::V
end

function LogDensityProblems.capabilities(::Type{<:CheckedLogDensity})
    return LogDensityProblems.LogDensityOrder{0}()
end
LogDensityProblems.dimension(c::CheckedLogDensity) = LogDensityProblems.dimension(c.ldf)

function LogDensityProblems.logdensity(c::CheckedLogDensity, x::AbstractVector{<:Real})
    vi = _evaluate(c.model, c.vi0, InitFromVector(x, c.ldf), nothing)
    _vector_params(vi, nothing)
    return getlogjoint_internal(vi)
end

# `logdensity(ldf, θ)` must reproduce the log densities recorded while extracting.
function _spot_check(ldf, θ, lp)
    n, m, _ = size(θ)
    ks = unique(round.(Int, range(1, n * m; length=min(NSPOT, n * m))))
    for k in ks
        i, j = Tuple(CartesianIndices((n, m))[k])
        a = LogDensityProblems.logdensity(ldf, θ[i, j, :])
        b = lp[i, j]
        abs(a - b) <= _tolerance(b) || throw(
            ArgumentError(
                "the log density of the model at draw $i of chain $j is $a when " *
                "evaluated from the unconstrained draw and $b when read from the chain. " *
                "Is the model random given its parameters (`rand` outside a tilde " *
                "statement)?",
            ),
        )
    end
    return nothing
end

end
