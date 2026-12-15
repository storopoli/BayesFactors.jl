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
  `condlimit / 10`.
- `:diagonal`: no more fitting draws than parameters, or the ridge did not help. Only the
  variances are used.

A parameter with zero variance in the fitting draws is an error.

The condition number limit is a numerical safeguard: the Cholesky factor of a correlation
matrix is reliable well beyond `1e12`, and a ridge widens the proposal in the posterior's
thinnest direction, which lowers the overlap.

`NormalProposal(μ, Σ)` is a fixed proposal with mean `μ` and covariance `Σ`, which must be
symmetric and positive definite. It is not fitted, so every posterior draw goes into the
estimator.

The result of [`bridgesampling`](@ref) stores the proposal it used in its `proposal` field.
Its `covariance` field is one of `:unfitted`, `:fixed`, `:full`, `:ridge` or `:diagonal`,
`ridge` holds the `λ` that was added (`0.0` otherwise), and `cond` the condition number of
the fitting draws' correlation matrix (`NaN` when it was not computed). `mean(p)` and
`cov(p)` from `Statistics` return the mean and covariance.
"""
struct NormalProposal
    mean::Vector{Float64}
    chol::LowerTriangular{Float64,Matrix{Float64}}
    covariance::Symbol
    ridge::Float64
    cond::Float64
    condlimit::Float64
end

function NormalProposal(; condlimit::Real=1e12)
    condlimit > 1 || throw(ArgumentError("`condlimit` must be > 1, got $condlimit"))
    L = LowerTriangular(zeros(0, 0))
    return NormalProposal(Float64[], L, :unfitted, 0.0, NaN, Float64(condlimit))
end

function NormalProposal(μ::AbstractVector{<:Real}, Σ::AbstractMatrix{<:Real})
    d = length(μ)
    size(Σ) == (d, d) ||
        throw(DimensionMismatch("the covariance is $(size(Σ)), the mean has length $d"))
    all(isfinite, μ) && all(isfinite, Σ) ||
        throw(ArgumentError("the mean and covariance must be finite"))
    S = Matrix{Float64}(Σ)
    isapprox(S, S'; rtol=1e-10) || throw(ArgumentError("the covariance is not symmetric"))
    C = cholesky(Symmetric(S); check=false)
    issuccess(C) || throw(ArgumentError("the covariance is not positive definite"))
    return NormalProposal(Vector{Float64}(μ), C.L, :fixed, 0.0, NaN, NaN)
end

_isfitted(p::NormalProposal) = p.covariance !== :unfitted
_dimension(p::NormalProposal) = length(p.mean)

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
    μ = vec(mean(X; dims=1))
    v = vec(var(X; dims=1))
    zero_var = findall(<=(0), v)
    isempty(zero_var) || throw(
        ArgumentError(
            "parameter(s) $(zero_var) have zero variance in the $n fitting draws; " *
            "remove constant parameters before bridge sampling",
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
    # Smallest ridge that gives cond(R + ridge I) = condlimit / 10.
    target = p.condlimit / 10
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
