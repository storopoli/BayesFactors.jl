# Default Bayes factor tests: helpers shared by the three tests, and the JZS t-test.

# Relative tolerance of the quadratures, and the estimated relative error above which a
# quadrature counts as failed.
const _QUAD_RTOL = 1e-12
const _QUAD_FAIL = 1e-8

# Rounding error of a log Bayes factor computed as a sum of terms whose absolute values add
# up to `mag`: each term carries a relative error of a few eps.
_rounding(mag) = 4 * eps() * mag

# exp(f(m + s z) − fm). One concrete type for every integrand, so that `quadgk` is compiled
# once for all three tests rather than once per closure.
struct _Centred
    f::Function
    m::Float64
    s::Float64
    fm::Float64
end
(g::_Centred)(z::Float64) = exp(g.f(g.m + g.s * z)::Float64 - g.fm)

# log ∫ exp(f(u)) du over the real line, and the error of that log as estimated by
# `quadgk`. `modes` are local maxima of f (at least one). The integral is taken in
# z = (u − m)/s around the highest mode m, with s the width of that mode, breakpoints at
# every mode, and f centred on its maximum before exponentiating. A quadrature that fails
# throws.
function _logintegral(@nospecialize(f), modes, s)
    fm, i = findmax(f, modes)
    isfinite(fm) || error("the log integrand is $fm at its mode; the quadrature failed")
    m = modes[i]
    (isfinite(s) && s > 0) || (s = 1.0)
    pts = sort!(unique!([(x - m) / s for x in modes]))
    I, E = quadgk(_Centred(f, m, s, fm), -Inf, pts..., Inf; rtol=_QUAD_RTOL, maxevals=10^5)
    if !(isfinite(I) && I > 0 && E <= _QUAD_FAIL * I)
        error(
            "the quadrature failed: integral $I with estimated error $E after centring " *
            "on the mode",
        )
    end
    return fm + log(s) + log(I), E / I
end

# The root of a decreasing function d, bracketed by expanding from x0 and then bisected.
function _decreasing_root(d, x0)
    lo, hi = x0 - 1.0, x0 + 1.0
    step = 1.0
    while !(d(lo) > 0)
        step *= 2
        lo = x0 - step
        step > 1e300 && error("no root found below $x0")
    end
    step = 1.0
    while !(d(hi) < 0)
        step *= 2
        hi = x0 + step
        step > 1e300 && error("no root found above $x0")
    end
    return _bisect(d, lo, hi)
end

# Bisection for d(lo) > 0 ≥ d(hi), to the resolution of Float64.
function _bisect(d, lo, hi)
    for _ in 1:2000
        mid = (lo + hi) / 2
        (mid <= lo || mid >= hi) && break
        d(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

function _check_rscale(rscale)
    rscale isa Real ||
        throw(ArgumentError("rscale must be a real number, got a $(typeof(rscale))"))
    (isfinite(rscale) && rscale > 0) ||
        throw(ArgumentError("rscale must be positive and finite, got $rscale"))
    return Float64(rscale)
end

# A data vector as Float64 values, after checking for missing and non-finite values.
function _data(x, name)
    any(ismissing, x) &&
        throw(ArgumentError("$name contains missing values; remove them before the test"))
    all(v -> v isa Real, x) ||
        throw(ArgumentError("$name must contain real numbers, got eltype $(eltype(x))"))
    all(isfinite, x) || throw(ArgumentError("$name contains NaN or infinite values"))
    return Float64[v for v in x]
end

function _count(n, name)
    n isa Integer || throw(ArgumentError("$name must be an integer, got $n"))
    return Int(n)
end

_label(test, rscale) = string(test, ", rscale = ", round(rscale; sigdigits=4))

"""
    ttestbf(x; μ0 = 0, rscale = √2/2) -> BayesFactor
    ttestbf(x, y; paired = false, rscale = √2/2) -> BayesFactor
    ttestbf(; t, n1, n2 = 0, rscale = √2/2) -> BayesFactor

The JZS Bayes factor for a two-sided t-test (Rouder et al. 2009, Psychonomic Bulletin and
Review 16, 225-237): the evidence for a non-zero standardised effect `δ` over `δ = 0`.

The data are normal with unknown variance, which has the Jeffreys prior `1/σ²` under both
hypotheses. Under the alternative `δ ~ Cauchy(0, rscale)`, written as
`δ | g ~ N(0, g rscale²)` with `g ~ InverseGamma(1/2, 1/2)`. The Bayes factor depends on
the data only through the t statistic, an effective sample size `N` and the degrees of
freedom `ν`:

    BF₁₀ = ∫₀^∞ (1 + N g r²)^(−1/2) (1 + t² / ((1 + N g r²) ν))^(−(ν+1)/2)
               (2π)^(−1/2) g^(−3/2) e^(−1/(2g)) dg  ÷  (1 + t²/ν)^(−(ν+1)/2)

with `r = rscale`. The integral is taken by adaptive Gauss-Kronrod quadrature over `log g`;
the result's `abserr` is its estimated error on the log scale.

- `ttestbf(x; μ0)`: one-sample test of the mean of `x` against `μ0`. `N = n`, `ν = n − 1`,
  `t = (mean(x) − μ0) / (std(x) / √n)`; at least 2 observations.
- `ttestbf(x, y; paired = true)`: the one-sample test on `x .- y`.
- `ttestbf(x, y)`: two-sample test with pooled variance, `δ` the difference in means over
  the common standard deviation. `N = n₁n₂/(n₁ + n₂)`, `ν = n₁ + n₂ − 2`; at least one
  observation in each group and three in all.
- `ttestbf(; t, n1, n2 = 0)`: from the t statistic; `n2 = 0` is the one-sample (or paired)
  test with `n1` observations, otherwise the two-sample test with group sizes `n1` and
  `n2`.

The default `rscale = √2/2` is R BayesFactor's `"medium"`; its `"wide"` and `"ultrawide"`
are `1` and `√2`.

Constant data (zero standard deviation, or zero pooled standard deviation), missing, `NaN`
or infinite values, too few observations and a non-positive `rscale` are errors. An
infinite `t` gives `logbf = Inf`, the limit of the Bayes factor as `|t| → ∞`.

```jldoctest
julia> bf = ttestbf(; t = 2.5, n1 = 20);

julia> round(logbf(bf); digits = 6)
0.994046
```
"""
function ttestbf(x::AbstractVector; μ0::Real=0, rscale::Real=√2 / 2)
    xs = _data(x, "x")
    isfinite(μ0) || throw(ArgumentError("μ0 must be finite, got $μ0"))
    return _onesample(xs, Float64(μ0), _check_rscale(rscale), "one-sample")
end

function ttestbf(
    x::AbstractVector, y::AbstractVector; paired::Bool=false, rscale::Real=√2 / 2
)
    xs, ys = _data(x, "x"), _data(y, "y")
    r = _check_rscale(rscale)
    if paired
        length(xs) == length(ys) || throw(
            DimensionMismatch(
                "paired samples must have equal lengths, got $(length(xs)) and " *
                "$(length(ys))",
            ),
        )
        return _onesample(xs .- ys, 0.0, r, "paired")
    end
    n1, n2 = length(xs), length(ys)
    _check_sizes(n1, n2)
    if allequal(xs) && allequal(ys)
        throw(ArgumentError("both samples are constant; the t statistic is undefined"))
    end
    ss = sum(abs2, xs .- mean(xs)) + sum(abs2, ys .- mean(ys))
    sp = sqrt(ss / (n1 + n2 - 2))
    t = (mean(xs) - mean(ys)) / (sp * sqrt(1 / n1 + 1 / n2))
    return _ttest(t, n1, n2, r)
end

function ttestbf(; t::Real, n1, n2=0, rscale::Real=√2 / 2)
    isnan(t) && throw(ArgumentError("the t statistic is NaN"))
    n1, n2 = _count(n1, "n1"), _count(n2, "n2")
    n2 < 0 && throw(ArgumentError("n2 must be ≥ 0, got $n2"))
    if n2 == 0
        n1 >= 2 || throw(
            ArgumentError("the one-sample t-test needs at least 2 observations, got $n1"),
        )
    else
        _check_sizes(n1, n2)
    end
    return _ttest(Float64(t), n1, n2, _check_rscale(rscale))
end

function _check_sizes(n1, n2)
    (n1 >= 1 && n2 >= 1 && n1 + n2 >= 3) || throw(
        ArgumentError(
            "the two-sample t-test needs at least one observation per group and three " *
            "in all, got $n1 and $n2",
        ),
    )
    return nothing
end

function _onesample(d, μ0, r, kind)
    n = length(d)
    n >= 2 || throw(ArgumentError("the $kind t-test needs at least 2 observations, got $n"))
    allequal(d) && throw(
        ArgumentError(
            "the $(kind == "paired" ? "differences are" : "data are") constant; the t " *
            "statistic is undefined",
        ),
    )
    t = (mean(d) - μ0) / (std(d) / sqrt(n))
    return _ttest(t, n, 0, r; kind)
end

function _ttest(t, n1, n2, r; kind=n2 == 0 ? "one-sample" : "two-sample")
    N, ν = n2 == 0 ? (n1, n1 - 1) : (n1 * n2 / (n1 + n2), n1 + n2 - 2)
    l, err = _jzs_logbf(t, Float64(N), Float64(ν), r)
    return BayesFactor(l; abserr=err, label=_label("JZS t-test, $kind", r))
end

# log BF₁₀ of the JZS t-test as an integral over u = log g. With s = u + log(N r²) and
# x = t²/ν the log integrand, Jacobian g included, is
#   h(u) = −log(1 + eˢ)/2 + (ν + 1)/2 · log((1 + x) / (1 + x/(1 + eˢ)))
#          − log(2π)/2 − u/2 − e^(−u)/2,
# the denominator of the Bayes factor folded into the second term, which is written as
# log1pexp(q) with q = log(x) + log σ(s) − log(1 + x σ(−s)) so that it stays finite for
# any finite t. Every stationary point of h lies in (−log 2, log(1 + (ν + 1)x/(N r²))):
# below, h′ > −1 + e^(−u)/2 > 0, and above, h′ < −1/2 + e^(−u)(1 + (ν + 1)x/(N r²))/2 < 0.
# h can have two local maxima (small ν with large t or a small scale), so the interval is
# scanned for every one, and each becomes a breakpoint. The error is the quadrature's
# estimate plus the rounding error of the terms of h, which matters when they are large.
function _jzs_logbf(t, N, ν, r)
    isinf(t) && return Inf, 0.0
    lx = 2 * log(abs(t)) - log(ν)
    c = log(N) + 2 * log(r)
    function h(u)
        isfinite(u) || return -Inf
        s = u + c
        q = lx - log1pexp(-s) - log1pexp(lx - log1pexp(s))
        return -log1pexp(s) / 2 + (ν + 1) / 2 * log1pexp(q) - u / 2 - exp(-u) / 2 -
               log(2π) / 2
    end
    function dh(u)
        s = u + c
        w = lx - log1pexp(s)
        q = lx - log1pexp(-s) - log1pexp(w)
        return -logistic(s) / 2 +
               (ν + 1) / 2 * logistic(q) * (logistic(-s) + logistic(w) * logistic(s)) -
               1 / 2 + exp(-u) / 2
    end
    lo = -log(2.0) - 0.01
    hi = log1pexp(log(ν + 1) + lx - c) + 0.01
    k = clamp(ceil(Int, (hi - lo) / 0.05), 2, 4000)
    grid = range(lo, hi; length=k + 1)
    d = dh.(grid)
    modes = Float64[]
    for i in 1:k
        if d[i] > 0 && !(d[i + 1] > 0)
            push!(modes, _bisect(dh, grid[i], grid[i + 1]))
        end
    end
    isempty(modes) && error("no mode found for the JZS integrand (t = $t, N = $N, ν = $ν)")
    m = modes[argmax(h.(modes))]
    δ = 1e-5 * max(1.0, abs(m))
    s = 1 / sqrt(-(dh(m + δ) - dh(m - δ)) / (2δ))
    l, err = _logintegral(h, modes, s)
    # The terms of h at the mode, and those inside q, which (ν + 1)/2 multiplies.
    sm = m + c
    w = lx - log1pexp(sm)
    q = lx - log1pexp(-sm) - log1pexp(w)
    inner = t == 0 ? 0.0 : log1pexp(q) + logistic(q) * (abs(lx) + log1pexp(-sm) + abs(w))
    mag = log1pexp(sm) / 2 + (ν + 1) / 2 * inner + abs(m) / 2 + exp(-m) / 2 + 1 + abs(l)
    return l, err + _rounding(mag)
end
