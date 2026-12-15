"""
    AbstractProposal

Supertype of the proposal distributions of [`bridgesampling`](@ref), which takes any
subtype as its `proposal` keyword and stores it in the `proposal` field of the
[`BridgeEstimate`](@ref).

v0.1 has one subtype, [`NormalProposal`](@ref). The interface for defining another is not
yet public, and may change in a minor version.
"""
abstract type AbstractProposal end

# The internal proposal interface. `bridgesampling` calls only these functions on a
# proposal `p`, so a new subtype needs methods for them and no change to `bridgesampling`:
#
# - `_isfitted(p) -> Bool`: `true` for a proposal that is ready to use (fixed); `false` for
#   one that must first be fitted to the draws.
# - `_dimension(p) -> Int`: the number of parameters of a proposal ready to use.
# - `_fit(p, X::Matrix{Float64})`: the proposal fitted to `X`, a (draws, parameters)
#   matrix of fitting draws, ready to use. It returns a proposal of the same type as `p`, so
#   that the type of the result of `bridgesampling` follows from the type of `p`.
# - `_rand(rng, p, n) -> Matrix{Float64}`: `n` draws as a (parameters, draws) matrix.
# - `_logpdf(p, X::Matrix{Float64}) -> Vector{Float64}`: the normalised log density at each
#   column of `X`, a (parameters, draws) matrix.
#
# Two have defaults:
#
# - `_proposal_flag(p, nfit, nparams)`: the warning text of the `:proposal` flag, or
#   `nothing` when the flag does not fire. Default `nothing`.
# - `_summary(p) -> String`: what the `proposal:` line of the printed `BridgeEstimate` says
#   about the fitted proposal. Default the name of the type.

_proposal_flag(::AbstractProposal, nfit, nparams) = nothing
_summary(p::AbstractProposal) = string(nameof(typeof(p)))

"""
    NormalProposal(; condlimit = 1e12)
    NormalProposal(μ::AbstractVector, Σ::AbstractMatrix)

A multivariate normal proposal for [`bridgesampling`](@ref).

`NormalProposal(; condlimit)` is fitted to the posterior draws: mean and covariance of the
fitting draws, through a Cholesky factor. The fit is checked first, and the checks decide
which covariance is used:

- `:full`: more fitting draws than parameters, and the correlation matrix of the fitting
  draws has a condition number at most `condlimit` and a Cholesky factor.
- `:ridge`: the condition number exceeds `condlimit` or the factorisation fails. A ridge is
  added to the correlation matrix, `R + λI`, which is `Σ + λ diag(Σ)` on the covariance
  scale. `λ` is the smallest value that brings the condition number down to
  `max(condlimit / 10, √condlimit)`, which is `condlimit / 10` for `condlimit ≥ 100` and
  lies between 1 and `condlimit` for any `condlimit > 1`.
- `:diagonal`: no more fitting draws than parameters, or the ridge did not help. Only the
  variances are used.

A parameter that is constant in the fitting draws is an error, and so is a mean or variance
of the fitting draws that is not finite (draws too large for `Float64` arithmetic).

The condition number limit is a numerical safeguard: the Cholesky factor of a correlation
matrix is reliable well beyond `1e12`, and a ridge widens the proposal in the posterior's
thinnest direction, which lowers the overlap.

`NormalProposal(μ, Σ)` is a fixed proposal with mean `μ` and covariance `Σ`, which must be
finite, symmetric and positive definite after conversion to `Float64`. Symmetry is checked
entry by entry on the correlation scale: `|Σᵢⱼ − Σⱼᵢ| ≤ 1e-10 √(Σᵢᵢ Σⱼⱼ)`. It is not
fitted, so every posterior draw goes into the estimator.

The result of [`bridgesampling`](@ref) stores the proposal it used in its `proposal` field.
Its `covariance` field is one of `:unfitted`, `:fixed`, `:full`, `:ridge` or `:diagonal`,
`ridge` holds the `λ` that was added (`0.0` otherwise), and `cond` the condition number of
the fitting draws' correlation matrix (`NaN` when it was not computed). `mean(p)` and
`cov(p)` from `Statistics` return the mean and covariance.
"""
struct NormalProposal <: AbstractProposal
    mean::Vector{Float64}
    chol::LowerTriangular{Float64,Matrix{Float64}}
    covariance::Symbol
    ridge::Float64
    cond::Float64
    condlimit::Float64
end

function NormalProposal(; condlimit::Real=1e12)
    c = Float64(condlimit)
    c > 1 || throw(ArgumentError("`condlimit` must be > 1, got $condlimit"))
    L = LowerTriangular(zeros(0, 0))
    return NormalProposal(Float64[], L, :unfitted, 0.0, NaN, c)
end

function NormalProposal(μ::AbstractVector{<:Real}, Σ::AbstractMatrix{<:Real})
    d = length(μ)
    size(Σ) == (d, d) ||
        throw(DimensionMismatch("the covariance is $(size(Σ)), the mean has length $d"))
    m = Vector{Float64}(μ)
    S = Matrix{Float64}(Σ)
    all(isfinite, m) && all(isfinite, S) ||
        throw(ArgumentError("the mean and covariance must be finite as Float64"))
    sd = sqrt.(max.(LinearAlgebra.diag(S), 0.0))
    all(>(0), sd) || throw(ArgumentError("the covariance is not positive definite"))
    for j in 1:d, i in (j + 1):d
        abs(S[i, j] - S[j, i]) <= 1e-10 * sd[i] * sd[j] || throw(
            ArgumentError(
                "the covariance is not symmetric: entries ($i, $j) and ($j, $i) are " *
                "$(S[i, j]) and $(S[j, i])",
            ),
        )
    end
    C = cholesky(Symmetric(S); check=false)
    issuccess(C) || throw(ArgumentError("the covariance is not positive definite"))
    return NormalProposal(m, C.L, :fixed, 0.0, NaN, NaN)
end

_isfitted(p::NormalProposal) = p.covariance !== :unfitted
_dimension(p::NormalProposal) = length(p.mean)
_summary(p::NormalProposal) = string(p.covariance, " covariance")

# The ridge and diagonal fallbacks fire the `:proposal` flag.
function _proposal_flag(p::NormalProposal, nfit, nparams)
    p.covariance in (:ridge, :diagonal) || return nothing
    why = if isnan(p.cond)
        "$nfit fitting draws for $nparams parameters"
    else
        "correlation matrix condition number $(round(p.cond; sigdigits=3)), " *
        "$nfit fitting draws for $nparams parameters"
    end
    return "the proposal used the $(p.covariance) fallback ($why)"
end

function Statistics.mean(p::NormalProposal)
    _isfitted(p) || throw(ArgumentError("the proposal has not been fitted"))
    return copy(p.mean)
end

function Statistics.cov(p::NormalProposal)
    _isfitted(p) || throw(ArgumentError("the proposal has not been fitted"))
    return Matrix(p.chol * p.chol')
end

function Base.show(io::IO, p::NormalProposal)
    if _isfitted(p)
        print(io, "NormalProposal(", _dimension(p), " parameters, ", p.covariance, ")")
    else
        print(io, "NormalProposal(unfitted; condlimit = ", p.condlimit, ")")
    end
    return nothing
end

# Fit the proposal to `X`, a (draws, parameters) matrix.
function _fit(p::NormalProposal, X::AbstractMatrix{Float64})
    n, d = size(X)
    n >= 2 || throw(ArgumentError("at least 2 fitting draws are needed, got $n"))
    # Constancy is decided on the draws themselves: the variance of a constant column can
    # come out positive, because the computed mean of equal values can differ from them.
    constant = [k for k in 1:d if allequal(view(X, :, k))]
    isempty(constant) || throw(
        ArgumentError(
            "parameter(s) $(constant) are constant in the $n fitting draws; remove " *
            "constant parameters before bridge sampling",
        ),
    )
    μ = vec(mean(X; dims=1))
    v = vec(var(X; dims=1))
    bad = [k for k in 1:d if !(isfinite(μ[k]) && isfinite(v[k]) && v[k] > 0)]
    isempty(bad) || throw(
        ArgumentError(
            "the fitting draws of parameter(s) $(bad) have a mean or variance that is not " *
            "finite and positive in Float64 arithmetic; rescale the parameters",
        ),
    )
    s = sqrt.(v)
    diagonal = LowerTriangular(Matrix(Diagonal(s)))
    n > d || return NormalProposal(μ, diagonal, :diagonal, 0.0, NaN, p.condlimit)

    Z = (X .- μ') ./ s'
    R = Symmetric((Z' * Z) ./ (n - 1))
    λ = eigvals(R)
    c = first(λ) > 0 ? last(λ) / first(λ) : Inf
    if c <= p.condlimit
        C = cholesky(R; check=false)
        issuccess(C) && return NormalProposal(μ, _scale(s, C.L), :full, 0.0, c, p.condlimit)
    end
    # Smallest ridge that gives cond(R + ridge I) = target, with 1 < target < condlimit for
    # every condlimit > 1.
    target = max(p.condlimit / 10, sqrt(p.condlimit))
    ridge = max((last(λ) - target * first(λ)) / (target - 1), 0.0)
    if ridge > 0 && isfinite(ridge)
        C = cholesky(Symmetric(Matrix(R) + ridge * LinearAlgebra.I); check=false)
        issuccess(C) &&
            return NormalProposal(μ, _scale(s, C.L), :ridge, ridge, c, p.condlimit)
    end
    return NormalProposal(μ, diagonal, :diagonal, 0.0, c, p.condlimit)
end

_scale(s, L) = LowerTriangular(Diagonal(s) * Matrix(L))

# Proposal draws as a (parameters, draws) matrix.
function _rand(rng::AbstractRNG, p::NormalProposal, n::Integer)
    Z = randn!(rng, Matrix{Float64}(undef, _dimension(p), n))
    lmul!(p.chol, Z)
    Z .+= p.mean
    return Z
end

# Log density at each column of `X`, a (parameters, draws) matrix.
function _logpdf(p::NormalProposal, X::AbstractMatrix{Float64})
    d = _dimension(p)
    Z = X .- p.mean
    ldiv!(p.chol, Z)
    c = -d / 2 * log(2π) - sum(log, LinearAlgebra.diag(p.chol))
    return [c - sum(abs2, view(Z, :, k)) / 2 for k in axes(Z, 2)]
end
