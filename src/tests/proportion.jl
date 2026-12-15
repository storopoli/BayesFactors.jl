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
over the standardised log-odds `(λ − logit(p0))/rscale`; the result's `abserr` is the
estimated error on the log scale. At `p0 = 1/2` and `rscale = 1` the prior on `p` is
uniform.

The default `rscale = 1/2` is R BayesFactor's `"medium"`; its `"wide"` and `"ultrawide"`
are `√2/2` and `1`.

`y` and `n` are integers with `n ≥ 1` and `0 ≤ y ≤ n`; `y = 0` and `y = n` are valid.
`p0` and `rscale` are converted to `Float64` before they are checked: `p0` must lie
strictly between 0 and 1 (at 0 or 1 the prior has no centre), and `rscale` must be
positive and finite.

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
    p = _float(p0, "p0")
    0 < p < 1 || throw(
        ArgumentError(
            "p0 must lie strictly between 0 and 1, got $p0" *
            (p == p0 ? "" : " ($p as a Float64)") *
            "; logit(p0) is the centre of the prior",
        ),
    )
    r = _check_rscale(rscale)
    l, err = _proportion_logbf(y, n, p, r)
    label = string(_label("proportion test", r), ", p0 = ", round(p; sigdigits=4))
    return BayesFactor(l; abserr=err, label)
end

# log BF₁₀ for the proportion test as an integral over z = (λ − μ)/r, the log-odds
# standardised by the prior, so that a very small r does not make the peak narrower than the
# spacing of Float64 values near μ. The log integrand, the binomial log likelihood ratio at
# λ = μ + r z plus the standard logistic log density, is concave in z, so it has one mode,
# found by bisection on its derivative; −log of the logistic density has second derivative
# 2σ(z)σ(−z), with no cancellation. μ = log(p0) − log(1 − p0) is finite for subnormal p0.
# The error is the quadrature's estimate plus the rounding error of the terms of the
# integrand at the points that carry the mass, which grows with n.
function _proportion_logbf(y, n, p0, r)
    lp0, lq0 = log(p0), log1p(-p0)
    μ = lp0 - lq0
    k = n - y
    # A count of zero contributes nothing, also where its log probability is −Inf.
    term(count, lp) = count == 0 ? 0.0 : count * lp
    function h(z)
        isfinite(z) || return -Inf
        λ = μ + r * z
        a = abs(z)
        return term(y, -log1pexp(-λ) - lp0) + term(k, -log1pexp(λ) - lq0) - a -
               2 * log1pexp(-a)
    end
    function dh(z)
        λ = μ + r * z
        return r * (y * logistic(-λ) - k * logistic(λ)) - tanh(z / 2)
    end
    m = _decreasing_root(dh, 0.0)
    λm = μ + r * m
    d2 = r^2 * n * logistic(λm) * logistic(-λm) + 2 * logistic(m) * logistic(-m)
    l, err, mass = _logintegral(h, [m], 1 / sqrt(d2))
    function mag(z)
        λ = μ + r * z
        return y * (log1pexp(-λ) + abs(lp0)) +
               k * (log1pexp(λ) + abs(lq0)) +
               abs(z) +
               2 * log1pexp(-abs(z))
    end
    return l, err + _rounding(maximum(mag, mass) + abs(l))
end
