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

# Drops of the log integrand below a mode at which breakpoints are placed. Past the last,
# exp(f − f(m)) underflows, so the integral is taken over the finite interval between the
# outermost of these points. The first pass uses all of them, the second every other one.
const _DROPS = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 750.0)
const _DROPS2 = (2, 4, 6, 8, 10, 11)
# Breakpoints at drops up to this index carry the mass, for the rounding estimates.
const _MASS = 7

# Points beside the mode x0, where f(x0) = f0, in direction `dir` (±1) at which f falls
# below f0 − D for each D in _DROPS: NaN for a level that is not crossed before `bound`
# (a neighbouring mode) or before the step overflows. The step starts at `step` and doubles
# until f falls below the level, and the crossing is then bisected to 1e-3 of its distance
# from x0. Each level's search starts where the previous one ended. f need not be monotone
# beyond the first crossing; any point below the level ends the search.
function _crossings(f, x0, f0, dir, bound, step)
    out = fill(NaN, length(_DROPS))
    inside, δ = x0, step
    for (j, D) in enumerate(_DROPS)
        target = f0 - D
        outside = NaN
        while true
            x = x0 + dir * δ
            if dir * (x - bound) >= 0
                x = bound
                f(x) >= target && return out
                outside = x
                break
            end
            isfinite(x) || return out
            if !(f(x) >= target)
                outside = x
                break
            end
            inside = x
            δ *= 2
        end
        a, b = inside, outside
        for _ in 1:2000
            mid = (a + b) / 2
            (mid == a || mid == b || abs(b - a) <= 1e-3 * abs(b - x0)) && break
            f(mid) >= target ? (a = mid) : (b = mid)
        end
        out[j] = b
        inside, δ = a, abs(b - x0)
    end
    return out
end

# ∫ g over the segments between consecutive points of `pts`, each by its own call to
# `quadgk` with the given Gauss-Kronrod order, so that `quadgk` is compiled for one
# signature whatever the number of breakpoints. The absolute tolerance of each segment is
# its share of the relative tolerance of a first estimate of the total from one rule per
# segment; the errors add.
function _segments(g, pts, order)
    nseg = length(pts) - 1
    I0 = sum(i -> quadgk(g, pts[i], pts[i + 1]; order, maxevals=1)[1], 1:nseg)
    atol = _QUAD_RTOL * I0 / nseg
    I, E = 0.0, 0.0
    for i in 1:nseg
        Ii, Ei = quadgk(g, pts[i], pts[i + 1]; rtol=_QUAD_RTOL, atol, order, maxevals=10^4)
        I += Ii
        E += Ei
    end
    return I, E
end

# log ∫ exp(f(u)) du over the real line, an estimate of the error of that log, and the
# points around the modes that carry the mass. `modes` are the local maxima of f (at least
# one) and `s` a guess at the width of the highest; any non-positive or non-finite `s` is
# replaced. Breakpoints are placed at every mode and at the points where f has fallen by
# the amounts in _DROPS on each side of each mode, so the quadrature sees a plateau or a
# shoulder however narrow the peak at the mode is. Between breakpoints f changes by a
# bounded amount. The integral is computed twice, with all breakpoints and the 7-point
# Gauss-Kronrod rule, and with every other one and the 9-point rule; the error is the
# larger of the first pass's estimate and the difference of the two. f is centred on its
# maximum before exponentiating. A quadrature that fails throws.
function _logintegral(@nospecialize(f), modes, s)
    fv = [f(x)::Float64 for x in modes]
    fm, i = findmax(fv)
    isfinite(fm) || error("the log integrand is $fm at its mode; the quadrature failed")
    m = modes[i]
    # Modes far below the highest carry no mass.
    keep = [k for k in eachindex(modes) if fv[k] >= fm - last(_DROPS)]
    perm = sortperm(modes[keep])
    ms, fs = modes[keep][perm], fv[keep][perm]
    step = (isfinite(s) && s > 0) ? s : 1e-3 * max(1.0, abs(m))
    pts1, pts2, mass = copy(ms), copy(ms), copy(ms)
    lo, hi, w1 = -Inf, Inf, 0.0
    for k in eachindex(ms), dir in (-1, 1)
        bound = if dir < 0
            k > 1 ? ms[k - 1] : -Inf
        else
            k < length(ms) ? ms[k + 1] : Inf
        end
        xs = _crossings(f, ms[k], fs[k], dir, bound, step)
        append!(pts1, filter(!isnan, xs))
        append!(pts2, filter(!isnan, xs[collect(_DROPS2)]))
        append!(mass, filter(!isnan, xs[1:_MASS]))
        ms[k] == m && !isnan(xs[2]) && (w1 = max(w1, abs(xs[2] - m)))
        if !isfinite(bound) && !isnan(xs[end])
            dir < 0 ? (lo = xs[end]) : (hi = xs[end])
        end
    end
    sz = w1 > 0 ? w1 : step
    g = _Centred(f, m, sz, fm)
    z(x) = (x - m) / sz
    ends = (z(lo), z(hi))
    p1 = sort!(unique!(vcat([z(x) for x in pts1 if lo < x < hi], ends...)))
    p2 = sort!(unique!(vcat([z(x) for x in pts2 if lo < x < hi], ends...)))
    I, E = _segments(g, p1, 7)
    I2, _ = _segments(g, p2, 9)
    err = max(E, abs(I - I2))
    if !(isfinite(I) && I > 0 && err <= _QUAD_FAIL * I)
        error(
            "the quadrature failed: integral $I with estimated error $E, and $I2 with a " *
            "second set of breakpoints, after centring on the mode",
        )
    end
    return fm + log(sz) + log(I), err / I, mass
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

# A real input as a Float64, converted before it is checked so that a value that is finite
# in its own type but not as a Float64 is caught.
function _float(x, name)
    x isa Real || throw(ArgumentError("$name must be a real number, got a $(typeof(x))"))
    v = Float64(x)
    (isfinite(x) && !isfinite(v)) &&
        throw(ArgumentError("$name = $x is outside the range of Float64"))
    return v
end

function _check_rscale(rscale)
    r = _float(rscale, "rscale")
    (isfinite(r) && r > 0) || throw(
        ArgumentError(
            "rscale must be positive and finite, got $rscale" *
            (r == rscale ? "" : " ($r as a Float64)"),
        ),
    )
    return r
end

# A data vector as Float64 values, after checking for missing and non-finite values. Each
# value is converted before it is checked.
function _data(x, name)
    any(ismissing, x) &&
        throw(ArgumentError("$name contains missing values; remove them before the test"))
    all(v -> v isa Real, x) ||
        throw(ArgumentError("$name must contain real numbers, got eltype $(eltype(x))"))
    all(isfinite, x) || throw(ArgumentError("$name contains NaN or infinite values"))
    xs = Float64[v for v in x]
    all(isfinite, xs) ||
        throw(ArgumentError("$name contains values outside the range of Float64"))
    return xs
end

function _count(n, name)
    n isa Integer || throw(ArgumentError("$name must be an integer, got $n"))
    typemin(Int) <= n <= typemax(Int) ||
        throw(ArgumentError("$name = $n does not fit in an Int"))
    return Int(n)
end

_label(test, rscale) = string(test, ", rscale = ", round(rscale; sigdigits=4))

"""
    ttestbf(x; μ0 = 0, rscale = √2/2) -> BayesFactor
    ttestbf(x, y; paired = false, μ0 = 0, rscale = √2/2) -> BayesFactor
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
- `ttestbf(x, y; paired = true, μ0)`: the one-sample test on `x .- y`, of the mean
  difference against `μ0`.
- `ttestbf(x, y)`: two-sample test with pooled variance, `δ` the difference in means over
  the common standard deviation. `N = n₁n₂/(n₁ + n₂)`, `ν = n₁ + n₂ − 2`; at least one
  observation in each group and three in all. The null is equal means: a nonzero `μ0` is
  an error.
- `ttestbf(; t, n1, n2 = 0)`: from the t statistic; `n2 = 0` is the one-sample (or paired)
  test with `n1` observations, otherwise the two-sample test with group sizes `n1` and
  `n2`.

The default `rscale = √2/2` is R BayesFactor's `"medium"`; its `"wide"` and `"ultrawide"`
are `1` and `√2`.

Inputs are converted to `Float64`. From data, the t statistic is computed from the exact
differences of the stored values (from `μ0`, or between pairs and then from `μ0`) after
scaling by a power of 2, so the scale of the data matters only through the rounding of the
stored values, and nothing overflows or underflows. A nonzero `μ0` appears in the label of
the result.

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
    m0 = _float(μ0, "μ0")
    isfinite(m0) || throw(ArgumentError("μ0 must be finite, got $μ0"))
    r = _check_rscale(rscale)
    return _onesample(xs, fill(m0, length(xs)), r, "one-sample"; null=m0)
end

function ttestbf(
    x::AbstractVector,
    y::AbstractVector;
    paired::Bool=false,
    μ0::Real=0,
    rscale::Real=√2 / 2,
)
    xs, ys = _data(x, "x"), _data(y, "y")
    m0 = _float(μ0, "μ0")
    isfinite(m0) || throw(ArgumentError("μ0 must be finite, got $μ0"))
    r = _check_rscale(rscale)
    if paired
        length(xs) == length(ys) || throw(
            DimensionMismatch(
                "paired samples must have equal lengths, got $(length(xs)) and " *
                "$(length(ys))",
            ),
        )
        return _onesample(xs, ys, r, "paired"; μ0=m0)
    end
    m0 == 0 || throw(
        ArgumentError(
            "the two-sample t-test has no null difference in this version: its null is " *
            "equal means, so μ0 must be 0, got $μ0. μ0 applies to the paired test",
        ),
    )
    n1, n2 = length(xs), length(ys)
    _check_sizes(n1, n2)
    if _isconstant(xs) && _isconstant(ys)
        throw(ArgumentError("both samples are constant; the t statistic is undefined"))
    end
    return _ttest(_twosample_logt(xs, ys), n1, n2, r)
end

function ttestbf(; t::Real, n1, n2=0, rscale::Real=√2 / 2)
    isnan(t) && throw(ArgumentError("the t statistic is NaN"))
    tf = _float(t, "t")
    n1, n2 = _count(n1, "n1"), _count(n2, "n2")
    n2 < 0 && throw(ArgumentError("n2 must be ≥ 0, got $n2"))
    if n2 == 0
        n1 >= 2 || throw(
            ArgumentError("the one-sample t-test needs at least 2 observations, got $n1"),
        )
    else
        _check_sizes(n1, n2)
    end
    return _ttest(log(abs(tf)), n1, n2, _check_rscale(rscale))
end

# Written so that n1 + n2 cannot overflow.
function _check_sizes(n1, n2)
    (n1 >= 1 && n2 >= 1 && (n1 >= 2 || n2 >= 2)) || throw(
        ArgumentError(
            "the two-sample t-test needs at least one observation per group and three " *
            "in all, got $n1 and $n2",
        ),
    )
    return nothing
end

# == rather than allequal, so that 0.0 and −0.0 count as equal.
_isconstant(x) = all(==(first(x)), x)

# x .- y exactly: s + e == h (x − y) with s the rounded difference and h the factor 1 or
# 1/2. If a difference overflows, both are halved first (h = 1/2), which is exact for
# normal numbers and leaves the t statistic unchanged.
function _exactdiff(x, y)
    s, e = similar(x), similar(x)
    for h in (1.0, 0.5)
        for i in eachindex(x, y)
            a, b = h * x[i], h * y[i]
            s[i] = a - b
            v = s[i] - a
            e[i] = (a - (s[i] - v)) - (b + v)
        end
        all(isfinite, s) && return s, e, h
    end
    return throw(ArgumentError("the differences of the data overflow Float64"))
end

# The mean of the exact values sᵢ + eᵢ as m·2^k, and the log of the sum of their squared
# deviations from it in units of 2^(2k): −Inf if the deviations vanish. The values are
# scaled by 2^(−k), centred on the first value, and the deviations scaled again by a power
# of 2 before they are squared, so nothing overflows or underflows. The sum of squares is
# corrected for the rounding of the mean (the corrected two-pass algorithm).
function _moments(s, e)
    n = length(s)
    smax = maximum(abs, s)
    smax == 0 && return 0.0, 0, -Inf
    k = exponent(smax)
    o = ldexp(s[1], -k)
    w = [(ldexp(s[i], -k) - o) + ldexp(e[i], -k) for i in 1:n]
    mw = sum(w) / n
    d = w .- mw
    dmax = maximum(abs, d)
    dmax == 0 && return o + mw, k, -Inf
    j = exponent(dmax)
    c = sum(d) / n
    ss = sum(v -> ldexp(v, -j)^2, d) - n * ldexp(c, -j)^2
    lss = ss > 0 ? log(ss) + 2j * log(2.0) : -Inf
    return o + (mw + c), k, lss
end

# log |t| of the one-sample test on the exact differences x .- y, less μ0. μ0 is subtracted
# from the rounded differences s exactly, and the two rounding errors are added; their sum
# is rounded only at the scale of the errors themselves. When x .- y is exact the result is
# that of the one-sample test on x .- y against μ0. `null` is the null value the label
# names: μ0 here, and for the one-sample test the value that `y` is filled with.
function _onesample(x, y, r, kind; μ0=0.0, null=μ0)
    n = length(x)
    n >= 2 || throw(ArgumentError("the $kind t-test needs at least 2 observations, got $n"))
    s, e, h = _exactdiff(x, y)
    if μ0 != 0
        s, e2, h2 = _exactdiff(s, fill(h * μ0, n))
        e = e2 .+ h2 .* e
    end
    what = kind == "paired" ? "differences are" : "data are"
    if all(i -> s[i] == s[1] && e[i] == e[1], 1:n)
        throw(ArgumentError("the $what constant; the t statistic is undefined"))
    end
    m, _, lss = _moments(s, e)
    lss == -Inf && throw(
        ArgumentError(
            "the $what constant to within Float64 rounding; the t statistic is undefined",
        ),
    )
    lt = log(abs(m)) - (lss - log(n - 1.0)) / 2 + log(n) / 2
    suffix = null == 0 ? "" : string(", μ0 = ", round(null; sigdigits=4))
    return _ttest(lt, n, 0, r; kind, suffix)
end

# log |t| of the two-sample test: the means from the exact differences from a common
# origin, the first value of x, and the pooled sum of squares from each group's deviations
# from its own mean.
function _twosample_logt(x, y)
    n1, n2 = length(x), length(y)
    s, e, _ = _exactdiff(vcat(x, y), fill(x[1], n1 + n2))
    mx, kx, lx = _moments(view(s, 1:n1), view(e, 1:n1))
    my, ky, ly = _moments(view(s, (n1 + 1):(n1 + n2)), view(e, (n1 + 1):(n1 + n2)))
    # Everything in units of 2^K, which then cancels from t.
    K = max(kx, ky)
    diff = ldexp(mx, kx - K) - ldexp(my, ky - K)
    lss = logaddexp(lx + 2(kx - K) * log(2.0), ly + 2(ky - K) * log(2.0))
    lss == -Inf && throw(
        ArgumentError(
            "both samples are constant to within Float64 rounding; the t statistic is " *
            "undefined",
        ),
    )
    lsp = (lss - log(n1 + n2 - 2.0)) / 2
    return log(abs(diff)) - lsp - log(1 / n1 + 1 / n2) / 2
end

# N and ν in floating point, so that n1 n2 cannot overflow.
function _ttest(lt, n1, n2, r; kind=n2 == 0 ? "one-sample" : "two-sample", suffix="")
    f1, f2 = Float64(n1), Float64(n2)
    N, ν = n2 == 0 ? (f1, f1 - 1) : (1 / (1 / f1 + 1 / f2), f1 + f2 - 2)
    l, err = _jzs_logbf(lt, N, ν, r)
    return BayesFactor(l; abserr=err, label=_label("JZS t-test, $kind", r) * suffix)
end

# log BF₁₀ of the JZS t-test as an integral over u = log g, from lt = log |t|. With
# s = u + log(N r²), x = t²/ν, A = 1 + eˢ and w = log(x/A), the log integrand, Jacobian g
# included, is
#   h(u) = −log(A)/2 + (ν + 1)/2 · log((1 + x) / (1 + x/A)) − log(2π)/2 − u/2 − e^(−u)/2,
# the denominator of the Bayes factor folded into the second term, which is written as
# log1pexp(q) with q = log(x) + log σ(s) − log(1 + x σ(−s)) so that it stays finite for
# any finite t. Its derivative,
#   h′(u) = (ν − 1)/2 · σ(s) − (ν + 1)/2 · σ(s) σ(−w) + σ(−s) (e^(−u) + N r² − 1)/2,
# is written without the cancellation of its plain form, so that its sign is right on the
# plateau that h has for small ν and large t. Every stationary point of h lies in
# (−log 2, log(1 + (ν + 1)x/(N r²))): below, h′ > −1 + e^(−u)/2 > 0, and above,
# h′ < −1/2 + e^(−u)(1 + (ν + 1)x/(N r²))/2 < 0. h can have two local maxima (small ν
# with large t or a small scale), so the interval is scanned for every one, and each
# becomes a breakpoint. The error is the quadrature's estimate plus the rounding error of
# the terms of h at the points that carry the mass, which matters when they are large.
function _jzs_logbf(lt, N, ν, r)
    lt == Inf && return Inf, 0.0
    lx = 2 * lt - log(ν)
    c = log(N) + 2 * log(r)
    em1 = expm1(c)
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
        return (ν - 1) / 2 * logistic(s) - (ν + 1) / 2 * logistic(s) * logistic(-w) +
               logistic(-s) * (exp(-u) + em1) / 2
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
    isempty(modes) &&
        error("no mode found for the JZS integrand (t = $(exp(lt)), N = $N, ν = $ν)")
    m = modes[argmax(h.(modes))]
    δ = 1e-5 * max(1.0, abs(m))
    curv = -(dh(m + δ) - dh(m - δ)) / (2δ)
    l, err, mass = _logintegral(h, modes, 1 / sqrt(max(curv, 0.0)))
    # The terms of h, and those inside q, which (ν + 1)/2 multiplies.
    function mag(u)
        su = u + c
        w = lx - log1pexp(su)
        q = lx - log1pexp(-su) - log1pexp(w)
        inner = if lt == -Inf
            0.0
        else
            log1pexp(q) + logistic(q) * (abs(lx) + log1pexp(-su) + abs(w))
        end
        return log1pexp(su) / 2 + (ν + 1) / 2 * inner + abs(u) / 2 + exp(-u) / 2 + 1
    end
    return l, err + _rounding(maximum(mag, mass) + abs(l))
end
