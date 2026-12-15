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
sample correlation `r` and the sample size `n` (Ly et al. 2016, eq. 27):

    BF₁₀ = 2^(1 − 2/κ) √π / B(1/κ, 1/κ) · Γ((n + 2/κ − 1)/2) / Γ((n + 2/κ)/2)
           · ₂F₁((n − 1)/2, (n − 1)/2; (n + 2/κ)/2; r²).

The hypergeometric function is computed in log space from Euler's integral, in the form
that stays bounded as `r² → 1`, by adaptive Gauss-Kronrod quadrature; the result's
`abserr` is the estimated error on the log scale. Gamma ratios use log-beta functions.

- `correlationbf(x, y)`: from paired observations, with `r` the Pearson correlation;
  `x` and `y` must have equal lengths.
- `correlationbf(; r, n)`: from the sample correlation and the sample size.

The default `rscale = 1/3` is R BayesFactor's `"medium"`; its `"wide"` and `"ultrawide"`
are `√3/3` and `1`.

At least 3 observations are needed. Constant `x` or `y`, missing, `NaN` or infinite
values, `|r| > 1` and a non-positive `rscale` are errors. `|r| = 1` gives the limit of the
Bayes factor as `|r| → 1`: finite for `n < 2/κ + 2`, `Inf` from there on.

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
    _check_correlation_size(length(xs))
    allequal(xs) && throw(ArgumentError("x is constant; the correlation is undefined"))
    allequal(ys) && throw(ArgumentError("y is constant; the correlation is undefined"))
    r = clamp(Statistics.cor(xs, ys), -1.0, 1.0)
    return _correlationbf(r, length(xs), _check_rscale(rscale))
end

function correlationbf(; r::Real, n, rscale::Real=1 / 3)
    n = _count(n, "n")
    _check_correlation_size(n)
    -1 <= r <= 1 || throw(ArgumentError("the correlation must lie in [−1, 1], got $r"))
    return _correlationbf(Float64(r), n, _check_rscale(rscale))
end

function _check_correlation_size(n)
    n >= 3 ||
        throw(ArgumentError("the correlation test needs at least 3 observations, got $n"))
    return nothing
end

function _correlationbf(r, n, κ)
    l, err = _correlation_logbf(r, n, κ)
    return BayesFactor(l; abserr=err, label=_label("correlation test", κ))
end

# log BF₁₀ of eq. 27. With a = (n − 1)/2, c = (n + 2/κ)/2 and z = r², the constant is
#   log C = (1 − 2/κ) log 2 + log B(c − 1/2, 1/2) − log B(1/κ, 1/κ),
# since Γ(c − 1/2)/Γ(c) = B(c − 1/2, 1/2)/√π. ₂F₁(a, a; c; z) is bounded on [0, 1] when
# c > 2a, that is n < 2/κ + 2; otherwise Euler's transformation
#   ₂F₁(a, a; c; z) = (1 − z)^(c − 2a) ₂F₁(c − a, c − a; c; z)
# gives a bounded function. Either way it is ₂F₁(β, β; c; z) with β = min(a, c − a) and
# c > β > 0, which Euler's integral gives as
#   B(β, c − β)⁻¹ ∫ t^(β−1) (1 − t)^(c−β−1) (1 − zt)^(−β) dt.
# With t = logistic(w) the log integrand is
#   φ(w) = −(c − β) log(1 + e^w) − β log(1 − z + e^(−w)),
# a sum of concave functions, so it has one mode. 1 − z = (1 − |r|)(1 + |r|) is formed
# from r so that it keeps its relative accuracy as |r| → 1. The error is the quadrature's
# estimate plus the rounding error of the terms, which are large for large n.
function _correlation_logbf(r, n, κ)
    a = (n - 1) / 2
    c = (n + 2 / κ) / 2
    logC = (1 - 2 / κ) * log(2.0) + logbeta(c - 1 / 2, 1 / 2) - logbeta(1 / κ, 1 / κ)
    lε = log1p(-abs(r)) + log1p(abs(r))
    # At |r| = 1 the series diverges unless c > 2a.
    lε == -Inf && c <= 2a && return Inf, 0.0
    β = min(a, c - a)
    pre = a > c - a ? (c - 2a) * lε : 0.0
    φ(w) = isfinite(w) ? -(c - β) * log1pexp(w) - β * logaddexp(lε, -w) : -Inf
    dφ(w) = -(c - β) * logistic(w) + β * logistic(-w - lε)
    m = _decreasing_root(dφ, 0.0)
    d2 = (c - β) * logistic(m) * logistic(-m) + β * logistic(m + lε) * logistic(-m - lε)
    logI, err = _logintegral(φ, [m], 1 / sqrt(d2))
    lb = logbeta(β, c - β)
    l = logC + pre + logI - lb
    mag =
        abs((1 - 2 / κ) * log(2.0)) +
        abs(logbeta(c - 1 / 2, 1 / 2)) +
        abs(logbeta(1 / κ, 1 / κ)) +
        abs(pre) +
        abs(logI) +
        abs(lb) +
        (c - β) * log1pexp(m) +
        β * abs(logaddexp(lε, -m)) +
        abs(l)
    return l, err + _rounding(mag)
end
