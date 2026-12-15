# Default tests

```@meta
DocTestSetup = :(using BayesFactors)
DocTestFilters = [r"deterministic error: .*"]
```

The package has three default Bayesian tests, each with the priors of R's BayesFactor
package: the JZS t-test ([`ttestbf`](@ref)), a test of a binomial proportion
([`proportionbf`](@ref)) and a test of a correlation ([`correlationbf`](@ref)). Each is a
two-sided test of a point null, and each returns a [`BayesFactor`](@ref) of the
alternative over the null. The Bayes factors are one-dimensional integrals, computed by
adaptive Gauss-Kronrod quadrature, so there is no sampling and no Monte Carlo error: `nse`
is 0, and `abserr` holds the estimated error of the quadrature on the log scale. The
formulas are on the [Method](method.md) page.

## The t-test

The data are normal with unknown variance ``\sigma^2``, which has the prior
``p(\sigma^2) \propto 1/\sigma^2`` under both hypotheses. The null is a standardised effect
``\delta = 0``; under the alternative, ``\delta \sim \mathrm{Cauchy}(0, r)`` with
`rscale = r` (Rouder et al. 2009). For the one-sample test ``\delta = (\mu -
\mu_0)/\sigma``, and for the two-sample test ``\delta`` is the difference of the means over
the common standard deviation.

```jldoctest
julia> d = [0.3, -0.2, 0.5, 0.8, 0.1, 0.6, 0.4, -0.1, 0.7, 0.2];

julia> ttestbf(d)
BayesFactor: alternative over null (JZS t-test, one-sample, rscale = 0.7071)
  log BF: 1.66947
  BF:     5.30935
  deterministic error: 1.4e-13 (log scale)
```

The data are 5.3 times as probable under the alternative as under the null. The three
data forms are

- `ttestbf(x; μ0 = 0)`: one sample, mean against `μ0`, at least 2 observations;
- `ttestbf(x, y; paired = true, μ0 = 0)`: the one-sample test on `x .- y`, mean difference
  against `μ0`;
- `ttestbf(x, y)`: two samples with a common variance, at least one observation in each
  group and three in all. The null is equal means, and a nonzero `μ0` is an error.

The Bayes factor depends on the data only through the t statistic and the sample sizes, so
`ttestbf(; t, n1, n2 = 0)` computes it from summary statistics: `n2 = 0` is the one-sample
or paired test with `n1` observations, otherwise the two-sample test with group sizes `n1`
and `n2`.

```jldoctest
julia> d = [0.3, -0.2, 0.5, 0.8, 0.1, 0.6, 0.4, -0.1, 0.7, 0.2];

julia> t = sum(d) / length(d) / (sqrt(sum(abs2, d .- sum(d) / length(d)) / 9) / sqrt(10));

julia> logbf(ttestbf(; t, n1 = 10)) ≈ logbf(ttestbf(d))
true
```

```jldoctest
julia> a = [5.1, 4.9, 6.2, 5.8, 6.0, 5.5]; b = [4.2, 4.8, 5.0, 4.4, 5.1, 4.6, 4.9];

julia> ttestbf(a, b; rscale = 1)
BayesFactor: alternative over null (JZS t-test, two-sample, rscale = 1.0)
  log BF: 2.56189
  BF:     12.9604
  deterministic error: 1.7e-13 (log scale)
```

The `sleep` data in R's datasets package give the extra hours of sleep of ten patients
under two drugs. The paired test is the example in R's help page for `ttestBF`:

```jldoctest
julia> x = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];

julia> y = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];

julia> ttestbf(x, y; paired = true)
BayesFactor: alternative over null (JZS t-test, paired, rscale = 0.7071)
  log BF: 2.84833
  BF:     17.2589
  deterministic error: 1.7e-13 (log scale)
```

R's `ttestBF(x = sleep$extra[sleep$group == 1], y = sleep$extra[sleep$group == 2],
paired = TRUE)` gives the same Bayes factor, 17.25888.

With `μ0`, the paired test asks whether the mean difference is `μ0`. It is the one-sample
test on `x .- y` against `μ0`. The label names a nonzero `μ0`, for both tests:

```jldoctest
julia> x = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];

julia> y = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];

julia> ttestbf(x, y; paired = true, μ0 = -1)
BayesFactor: alternative over null (JZS t-test, paired, rscale = 0.7071, μ0 = -1.0)
  log BF: -0.319006
  BF:     0.726871
  deterministic error: 9.0e-14 (log scale)

julia> logbf(ttestbf(x, y; paired = true, μ0 = -1)) ≈ logbf(ttestbf(x .- y; μ0 = -1))
true
```

The mean difference in the data is -1.58. The Bayes factor of 0.73 slightly favours the
null that the mean difference is -1.

## The proportion test

`proportionbf(y, n; p0 = 0.5)` tests ``p = p_0`` for ``y`` successes in ``n`` trials. Under
the alternative the log-odds have a logistic prior centred on the null,
``\mathrm{logit}(p) \sim \mathrm{Logistic}(\mathrm{logit}(p_0), r)``, so the prior median
of ``p`` is ``p_0``. With ``p_0 = 1/2`` and ``r = 1`` the prior on ``p`` is uniform.

```jldoctest
julia> proportionbf(31, 50)
BayesFactor: alternative over null (proportion test, rscale = 0.5, p0 = 0.5)
  log BF: 0.179217
  BF:     1.19628
  deterministic error: 1.4e-13 (log scale)
```

31 successes in 50 trials hardly distinguish the two hypotheses: the Bayes factor is 1.2.

## The correlation test

`correlationbf(x, y)` tests ``\rho = 0`` for the correlation of a bivariate normal. The
means and standard deviations have Jeffreys priors under both hypotheses. Under the
alternative, ``(\rho + 1)/2 \sim \mathrm{Beta}(1/\kappa, 1/\kappa)`` with
`rscale = κ` (Ly, Verhagen and Wagenmakers 2016): ``\kappa = 1`` is the uniform prior on
``(-1, 1)``, and smaller values concentrate the prior around 0. The Bayes factor depends on
the data through the sample correlation ``r`` and the sample size ``n``, so
`correlationbf(; r, n)` computes it from those.

```jldoctest
julia> correlationbf(; r = 0.45, n = 25)
BayesFactor: alternative over null (correlation test, rscale = 0.3333)
  log BF: 1.25313
  BF:     3.50129
  deterministic error: 6.3e-14 (log scale)
```

## Default scales

The default scales are those of R's BayesFactor, whose named scales `"medium"`, `"wide"`
and `"ultrawide"` correspond to these numbers:

| Test | `"medium"` (default) | `"wide"` | `"ultrawide"` |
|:-----|:---------------------|:---------|:--------------|
| [`ttestbf`](@ref) | ``\sqrt{2}/2`` | 1 | ``\sqrt{2}`` |
| [`proportionbf`](@ref) | 1/2 | ``\sqrt{2}/2`` | 1 |
| [`correlationbf`](@ref) | 1/3 | ``\sqrt{3}/3`` | 1 |

The package takes the number: `rscale = 1` for R's `rscale = "wide"` in a t-test. The
label of each result names the scale. The package's test suite compares the three tests
with 1060 values computed by R's BayesFactor (version 0.9.12-4.8) and requires agreement
to ``10^{-6}`` on the log scale. 19 of them come from data sets in R's datasets package and
the examples of the BayesFactor manual: `sleep`, `ToothGrowth`, `chickwts`, `iris`,
`mtcars`, and two counts for the proportion test. For 120 further t-test values, R's own
quadrature is less accurate than that, and the comparison is with a high-precision
reference instead.

[Comparing models](comparison.md) shows how much the Bayes factor can depend on the scale.

## Input policy

Errors are `ArgumentError`s that say what is wrong, except where the table says otherwise.

| Input | Result |
|:------|:-------|
| one-sample or paired t-test with fewer than 2 observations | error |
| two-sample t-test with an empty group or fewer than 3 observations in all | error; one observation in a group is accepted |
| proportion test with ``n < 1``, or ``y`` outside ``0, \dots, n`` | error |
| correlation test with fewer than 3 observations | error |
| constant data: `x` (one sample), both groups (two samples), the differences (paired), `x` or `y` (correlation) | error |
| `NaN`, `Inf`, `-Inf` or `missing` in the data | error |
| `x` and `y` of different lengths, paired or correlation | `DimensionMismatch` |
| ``t = \pm\infty`` | `logbf = Inf`, the limit as ``\lvert t \rvert \to \infty`` |
| `t` that is `NaN`, or `μ0` not finite | error |
| `μ0` other than 0 in the two-sample t-test | error: its null is equal means |
| ``\lvert r \rvert = 1`` (summary form, or data exactly on a line) | the limit as ``\lvert r \rvert \to 1``: Gauss's formula for ``n < 2/\kappa + 2``, `Inf` from there on; a scale within rounding of ``2/(n - 2)`` counts as on the boundary, so `rscale = 1/3` gives `Inf` from ``n = 8`` |
| data within rounding of a line, but not on one | an ordinary finite result, from ``1 - r^2`` of the stored values |
| ``\lvert r \rvert > 1``, or `r` that is `NaN` | error |
| ``y = 0`` or ``y = n`` | an ordinary finite result |
| ``p_0 \le 0``, ``p_0 \ge 1``, or `NaN` | error: the prior is centred on ``\mathrm{logit}(p_0)`` |
| `rscale` that is not positive and finite | error |
| counts (`n1`, `n2`, `y`, `n`) that are not of an integer type, such as `10.0`, or do not fit in an `Int` | error |
| values of other real types, such as `BigFloat` | converted to `Float64` first: a finite value outside its range is an error, and so is a `p0` that rounds to 0 or 1, or an `rscale` that rounds to 0 |

Constant data are detected by comparing the values with `==`, so that `0.0` and `-0.0` are
equal, and in the paired test the exact differences. A test for a zero standard deviation
would miss `fill(0.1, 3)`, whose computed standard deviation is about ``10^{-17}``, and the
t statistic would be of order ``10^{16}``. The t statistic and the correlation from data
depend on the scale of the data only through the rounding of the stored values, and the t
statistic is that of the stored values, also when they lie far from `μ0` or from each other. A quadrature that fails
to reach its tolerance throws an `ErrorException` instead of returning a number.

```@meta
DocTestSetup = nothing
DocTestFilters = nothing
```
