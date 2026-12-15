"""
    proportionbf(y, n; p0 = 0.5, rscale = 1/2) -> BayesFactor

The Bayes factor for a two-sided test of a binomial proportion: `y` successes in `n` trials,
`p ≠ p0` against `p = p0`.

Under the alternative the log-odds have a logistic prior centred on the null value,
`logit(p) ~ Logistic(logit(p0), rscale)`, so the prior median of `p` is `p0` and the
prior is symmetric on the log-odds scale. This is the prior of R BayesFactor's
`proportionBF`. The Bayes factor is

    BF₁₀ = ∫ Binomial(y; n, logistic(λ)) Logistic(λ; logit(p0), rscale) dλ
           ÷ Binomial(y; n, p0),

computed with log-space probabilities throughout and adaptive Gauss-Kronrod quadrature
over `λ`; the result's `abserr` is the estimated error on the log scale. At `p0 = 1/2`
and `rscale = 1` the prior on `p` is uniform.

The default `rscale = 1/2` is R BayesFactor's `"medium"`; its `"wide"` and `"ultrawide"`
are `√2/2` and `1`.

`y` and `n` are integers with `n ≥ 1` and `0 ≤ y ≤ n`; `y = 0` and `y = n` are valid.
`p0` must lie strictly between 0 and 1 (at 0 or 1 the prior has no centre), and `rscale`
must be positive and finite.

```jldoctest
julia> round(logbf(proportionbf(7, 20)); digits = 6)
-0.036476
```
"""
function proportionbf(y, n; p0::Real=0.5, rscale::Real=1 / 2)
    y, n = _count(y, "y"), _count(n, "n")
    n >= 1 ||
        throw(ArgumentError("the proportion test needs at least one trial, got n = $n"))
    0 <= y <= n || throw(ArgumentError("y must lie in 0:n, got y = $y and n = $n"))
    0 < p0 < 1 || throw(
        ArgumentError(
            "p0 must lie strictly between 0 and 1, got $p0; logit(p0) is the " *
            "centre of the prior",
        ),
    )
    r = _check_rscale(rscale)
    l, err = _proportion_logbf(y, n, Float64(p0), r)
    label = string(_label("proportion test", r), ", p0 = ", round(Float64(p0); sigdigits=4))
    return BayesFactor(l; abserr=err, label)
end

# log BF₁₀ for the proportion test as an integral over the log-odds λ. The log integrand,
# the binomial log likelihood ratio plus the logistic log prior density, is concave in λ,
# so it has one mode, found by bisection on its derivative. The error is the quadrature's
# estimate plus the rounding error of the terms of the integrand, which grows with n.
function _proportion_logbf(y, n, p0, r)
    μ = logit(p0)
    k = n - y
    lp0, lq0 = log(p0), log1p(-p0)
    # A count of zero contributes nothing, also where its log probability is −Inf.
    term(count, lp) = count == 0 ? 0.0 : count * lp
    function h(λ)
        isfinite(λ) || return -Inf
        z = abs(λ - μ) / r
        ll = term(y, -log1pexp(-λ) - lp0) + term(k, -log1pexp(λ) - lq0)
        return ll - z - 2 * log1pexp(-z) - log(r)
    end
    dh(λ) = y * logistic(-λ) - k * logistic(λ) - tanh((λ - μ) / (2r)) / r
    m = _decreasing_root(dh, μ)
    d2 = n * logistic(m) * logistic(-m) + (1 - tanh((m - μ) / (2r))^2) / (2r^2)
    l, err = _logintegral(h, [m], 1 / sqrt(d2))
    z = abs(m - μ) / r
    mag =
        y * (log1pexp(-m) + abs(lp0)) +
        k * (log1pexp(m) + abs(lq0)) +
        z +
        2 * log1pexp(-z) +
        abs(log(r)) +
        abs(l)
    return l, err + _rounding(mag)
end
