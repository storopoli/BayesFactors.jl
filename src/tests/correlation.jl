"""
    correlationbf(x, y; rscale = 1/3) -> BayesFactor
    correlationbf(; r, n, rscale = 1/3) -> BayesFactor

The Bayes factor for a two-sided test of the correlation `ρ` of a bivariate normal,
`ρ ≠ 0` against `ρ = 0` (Ly, Verhagen and Wagenmakers 2016, Journal of Mathematical
Psychology 72, 19-32).

The means and standard deviations have Jeffreys priors under both hypotheses. Under the
alternative `ρ` has the stretched beta prior on `(−1, 1)` with both shape parameters
`1/κ`, `κ = rscale`: `(ρ + 1)/2 ~ Beta(1/κ, 1/κ)`. `κ = 1` is the uniform prior; smaller
values concentrate the prior around 0. The Bayes factor depends on the data through the
sample correlation `r` and the sample size `n` (Ly et al. 2016, eq. 25):

    BF₁₀ = 2^(1 − 2/κ) √π / B(1/κ, 1/κ) · Γ((n + 2/κ − 1)/2) / Γ((n + 2/κ)/2)
           · ₂F₁((n − 1)/2, (n − 1)/2; (n + 2/κ)/2; r²).

The hypergeometric function is computed in log space from Euler's integral, in a form
that stays bounded as `r² → 1` where it can, by adaptive Gauss-Kronrod quadrature; the
result's `abserr` is the estimated error on the log scale. The constant is computed as
`B((n − 1)/2 + 1/κ, 1/2) / B(1/κ, 1/2)`, the same by the duplication formula, without
the cancellation of large terms when `κ` is small. `r = 0` needs no integral.

- `correlationbf(x, y)`: from paired observations, with `r` the Pearson correlation;
  `x` and `y` must have equal lengths. `1 − r²` is computed as the squared residual of one
  centred, scaled vector on the other, and in exact integer arithmetic on the stored
  values when it is below 1e-3, so that data within rounding of a straight line keep
  their information. Only data that lie exactly on a line give `|r| = 1`.
- `correlationbf(; r, n)`: from the sample correlation and the sample size. `1 − r²` is
  computed in the precision of `r` before it is converted to `Float64`.

The default `rscale = 1/3` is R BayesFactor's `"medium"`; its `"wide"` and `"ultrawide"`
are `√3/3` and `1`.

At least 3 observations are needed. Constant `x` or `y`, missing, `NaN` or infinite
values, `|r| > 1` and a non-positive `rscale` are errors. `|r| = 1` gives the limit of the
Bayes factor as `|r| → 1`: finite for `n < 2/κ + 2`, where it follows from Gauss's
formula `₂F₁(a, a; c; 1) = Γ(c)Γ(c − 2a)/Γ(c − a)²`, and `Inf` from there on. A scale
within rounding of `2/(n − 2)` counts as equal to it, so `rscale = 1/3` gives `Inf` from
`n = 8`.

```jldoctest
julia> round(logbf(correlationbf(; r = 0.5, n = 20)); digits = 6)
1.233167
```
"""
function correlationbf(x::AbstractVector, y::AbstractVector; rscale::Real=1 / 3)
    xs, ys = _data(x, "x"), _data(y, "y")
    length(xs) == length(ys) || throw(
        DimensionMismatch(
            "x and y must have equal lengths, got $(length(xs)) and $(length(ys))"
        ),
    )
    n = length(xs)
    _check_correlation_size(n)
    _isconstant(xs) && throw(ArgumentError("x is constant; the correlation is undefined"))
    _isconstant(ys) && throw(ArgumentError("y is constant; the correlation is undefined"))
    κ = _check_rscale(rscale)
    lε, δ = _correlation_residual(xs, ys)
    l, err = _correlation_logbf(lε, n, κ)
    # The rounding error of log(1 − r²), which a log Bayes factor of size up to n times it
    # carries.
    err = isfinite(l) ? err + n * δ : err
    return BayesFactor(l; abserr=err, label=_label("correlation test", κ))
end

function correlationbf(; r::Real, n, rscale::Real=1 / 3)
    n = _count(n, "n")
    _check_correlation_size(n)
    -1 <= r <= 1 || throw(ArgumentError("the correlation must lie in [−1, 1], got $r"))
    κ = _check_rscale(rscale)
    l, err = _correlation_logbf(_log1mr2(r), n, κ)
    return BayesFactor(l; abserr=err, label=_label("correlation test", κ))
end

function _check_correlation_size(n)
    n >= 3 ||
        throw(ArgumentError("the correlation test needs at least 3 observations, got $n"))
    return nothing
end

# log(1 − r²) for a correlation r in [−1, 1], computed in the precision of r (at least
# that of a BigFloat for a type other than Float64), so that a value within rounding of
# ±1 as a Float64 keeps its distance from ±1.
function _log1mr2(r::Float64)
    a = abs(r)
    return a < 0.5 ? log1p(-a^2) : log1p(-a) + log1p(a)
end
function _log1mr2(r::Real)
    a = abs(r isa BigFloat ? r : BigFloat(r))
    lε = Float64(log1p(-a) + log1p(a))
    (lε == -Inf && abs(r) != 1) &&
        throw(ArgumentError("1 − r² for r = $r is below the range of Float64"))
    return lε
end

# log(1 − r²) of the data, and an estimate of its absolute rounding error. 1 − r² is the
# squared norm of the residual v − r u, for u and v the centred x and y scaled to unit
# length and r = u·v, which keeps its relative accuracy, about eps/√(1 − r²), as |r| → 1.
# Below 1e-3 it is computed exactly from the stored values instead.
function _correlation_residual(x, y)
    u, v = _unit_centred(x), _unit_centred(y)
    r = clamp(sum(u .* v), -1.0, 1.0)
    res = sum(abs2, v .- r .* u)
    res >= 1e-3 && return min(log(res), 0.0), 8 * eps() / sqrt(res)
    return _exact_log1mr2(x, y), 0.0
end

# x centred and scaled to unit length, by powers of 2 so that nothing overflows or
# underflows, with the mean of the deviations subtracted a second time for the rounding of
# the first mean.
function _unit_centred(x)
    xs = ldexp.(x, -exponent(maximum(abs, x)))
    d = xs .- sum(xs) / length(xs)
    d .-= sum(d) / length(d)
    d = ldexp.(d, -exponent(maximum(abs, d)))
    return d ./ sqrt(sum(abs2, d))
end

# log(1 − r²) from the exact values of the data: each vector is a vector of integers times
# a power of 2, and with Sxy = n Σxᵢyᵢ − Σxᵢ Σyᵢ and so on,
# 1 − r² = (Sxx Syy − Sxy²) / (Sxx Syy). −Inf only if the points lie exactly on a line.
function _exact_log1mr2(x, y)
    X, Y = _integers(x), _integers(y)
    n = length(X)
    sx, sy = sum(X), sum(Y)
    Sxx = n * sum(abs2, X) - sx^2
    Syy = n * sum(abs2, Y) - sy^2
    Sxy = n * sum(X .* Y) - sx * sy
    det = Sxx * Syy - Sxy^2
    det == 0 && return -Inf
    return Float64(log(BigFloat(det)) - log(BigFloat(Sxx)) - log(BigFloat(Syy)))
end

# Float64 values as BigInt integers times a common power of 2 (the power is dropped: the
# correlation does not depend on it).
function _integers(x)
    k = minimum(v -> v == 0 ? typemax(Int) : exponent(v) - 52, x)
    return [BigInt(ldexp(BigFloat(v; precision=64), -k)) for v in x]
end

# log BF₁₀ of eq. 25 from lε = log(1 − r²). With a = (n − 1)/2, c = (n + 2/κ)/2 and
# z = r², the constant is
#   log C = log B(c − 1/2, 1/2) − log B(1/κ, 1/2),
# since Γ(c − 1/2)/Γ(c) = B(c − 1/2, 1/2)/√π and, by the duplication formula,
# B(1/κ, 1/κ) = 2^(1 − 2/κ) B(1/κ, 1/2). c − 1/2 = a + 1/κ and c − a = 1/κ + 1/2 are formed
# directly, and c − 2a = (1 − κ(n/2 − 1))/κ with a fused multiply-add, so that its sign and
# size are right when c is close to 2a. When 1 − κ(n/2 − 1) is within 4 eps of 0, the scale
# is within rounding of 2/(n − 2), and c = 2a is taken: rscale = 1/3 at n = 8 is the
# boundary, whatever the last bit of the Float64 nearest 1/3.
#
# At r = 0, ₂F₁ = 1. At |r| = 1 it is Γ(c)Γ(c − 2a)/Γ(c − a)² = B(a, c − 2a)/B(a, c − a)
# (Gauss) when c > 2a, and infinite otherwise. For |r| < 1, ₂F₁(a, a; c; z) is bounded on
# [0, 1] when c > 2a, that is n < 2/κ + 2. When c < 2a Euler's transformation
#   ₂F₁(a, a; c; z) = (1 − z)^(c − 2a) ₂F₁(c − a, c − a; c; z)
# gives a bounded function. At c = 2a neither is bounded: ₂F₁ grows like log(1/(1 − z)).
# Either way it is ₂F₁(β, β; c; z) with β = min(a, c − a) and c > β > 0, which Euler's
# integral gives as
#   B(β, c − β)⁻¹ ∫ t^(β−1) (1 − t)^(c−β−1) (1 − zt)^(−β) dt.
# With t = logistic(w) the log integrand is
#   φ(w) = −(c − β) log(1 + e^w) − β log(1 − z + e^(−w)),
# a sum of concave functions, so it has one mode. Its derivative,
#   φ′(w) = −(c − β) σ(w) + β σ(−w − log(1 − z)),
# is written as
#   φ′(w) = (c − β) σ(−w) − β σ(w + log(1 − z)) − |c − 2a|
# when |c − 2a| < β, to avoid cancellation on the plateau that φ has when c is close to 2a
# and z close to 1. When |c − 2a| ≥ β the first form has no cancellation and the second
# would have.
# The error is the quadrature's estimate plus the rounding error of the terms, which are
# large for large n or small κ.
function _correlation_logbf(lε, n, κ)
    a = (n - 1) / 2
    A = 1 / κ
    cma = A + 1 / 2
    g = fma(-κ, a - 1 / 2, 1.0)
    # A scale within rounding of 2/(n − 2) is taken to be that value: c = 2a.
    abs(g) <= 4 * eps() && (g = 0.0)
    d = g / κ
    b1, b2 = logbeta(a + A, 1 / 2), logbeta(A, 1 / 2)
    logC = b1 - b2
    cmag = abs(b1) + abs(b2)
    lε == 0 && return logC, _rounding(cmag + abs(logC))
    if lε == -Inf
        g <= 0 && return Inf, 0.0
        g1, g2 = logbeta(a, d), logbeta(a, cma)
        l = logC + g1 - g2
        return l, _rounding(cmag + abs(g1) + abs(g2) + abs(l))
    end
    β, cmβ = g > 0 ? (a, cma) : (cma, a)
    pre = g > 0 ? 0.0 : d * lε
    φ(w) = isfinite(w) ? -cmβ * log1pexp(w) - β * logaddexp(lε, -w) : -Inf
    function dφ(w)
        abs(d) >= β && return -cmβ * logistic(w) + β * logistic(-w - lε)
        return cmβ * logistic(-w) - β * logistic(w + lε) - abs(d)
    end
    m = _decreasing_root(dφ, 0.0)
    d2 = cmβ * logistic(m) * logistic(-m) + β * logistic(m + lε) * logistic(-m - lε)
    logI, err, mass = _logintegral(φ, [m], 1 / sqrt(d2))
    lb = logbeta(β, cmβ)
    l = logC + pre + logI - lb
    mag = cmag + abs(pre) + abs(logI) + abs(lb) + abs(l)
    mag += maximum(w -> cmβ * log1pexp(w) + β * abs(logaddexp(lε, -w)), mass)
    return l, err + _rounding(mag)
end
