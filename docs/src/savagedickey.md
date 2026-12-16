# Savage-Dickey

For a point null ``\theta = \theta_0`` nested in a model ``M_1``, the Bayes factor of
``M_1`` over the null model ``M_0`` can be computed from ``M_1`` alone [Dickey1971](@cite):

```math
\mathrm{BF}_{10} = \frac{p(\theta_0 \mid M_1)}{p(\theta_0 \mid y, M_1)},
```

the prior density of ``\theta`` at ``\theta_0`` over its posterior density there.
[`savagedickey`](@ref) estimates the posterior density from posterior draws of ``\theta``
under ``M_1``, and needs no draws from ``M_0`` and no log density.

## When the ratio is the Bayes factor

Write ``\psi`` for the other parameters of ``M_1``. The ratio equals the Bayes factor when
all four of these hold:

- ``M_0`` has the likelihood of ``M_1`` with ``\theta`` fixed at ``\theta_0``;
- the prior of ``\psi`` under ``M_0`` is the prior of ``\psi`` under ``M_1`` conditional on
  ``\theta = \theta_0``;
- the prior and posterior densities of ``\theta`` are finite and positive at ``\theta_0``;
- both densities are continuous at ``\theta_0``.

`savagedickey` checks the third condition for the prior and cannot check the first two,
because it never sees ``M_0``. When the parameters are independent a priori under ``M_1``
and ``M_0`` uses the same prior for ``\psi``, as in the example of the
[Turing models](turing.md) page, the second condition holds. When it fails, the ratio is
not the Bayes factor. [VerdinelliWasserman1995](@citet) give the correction factor for that
case, a posterior expectation of the ratio of the two priors of ``\psi``; this package
does not compute it. Bridge sampling both models and calling [`bayesfactor`](@ref) works
in every case.

`savagedickey` does not check the fourth condition either. A density can be changed at a
single point without changing the distribution, so the ratio at ``\theta_0`` is only
meaningful for continuous densities. At a jump the kernel estimate tends to the mean of the
two one-sided limits, while the prior's `logpdf` can give either side or neither, as for a
mixture of `Uniform(0, 1)` and `Uniform(1, 2)` at 1.

The null value must lie strictly inside the support of ``\theta``. A null on the boundary,
such as a variance of 0, is an error that points to bridge sampling.

## Two forms

`savagedickey(draws, prior, θ0)` takes the prior of ``\theta`` as a continuous
`UnivariateDistribution` from Distributions and uses its exact log density at `θ0`. The
support defaults to `extrema(prior)`.

`savagedickey(draws, prior_draws, θ0; support)` takes draws from the prior of ``\theta``
instead, for a derived quantity whose prior has no closed form, and estimates both
densities. `support = (lo, hi)` is then required. The two NSEs combine in quadrature, which
assumes that the prior draws are independent of the posterior draws.

`draws` (and `prior_draws`) is a vector for one chain or a `(draws, chains)` matrix, on the
original scale of ``\theta``. Each chain needs at least 10 draws, and draws that are
constant on the unconstrained scale are an error.

## The kernel estimate

The draws are mapped to an unconstrained scale ``u = u(\theta)``: unchanged for support
``(-\infty, \infty)``, ``\log(\theta - \mathrm{lo})`` or ``\log(\mathrm{hi} - \theta)`` for
one finite bound, and the logit of ``(\theta - \mathrm{lo}) / (\mathrm{hi} - \mathrm{lo})``
for two. A Gaussian kernel estimate of the density of ``u`` at ``u(\theta_0)`` is mapped
back with the Jacobian at ``\theta_0``. The bandwidth on the unconstrained scale is
``h = 0.9 \min(s, \mathrm{IQR}/1.34)\, n^{-1/5}``, with ``s`` the standard deviation and
``n`` the number of draws, unless `bandwidth` gives a positive number. `prior_bandwidth`
does the same for prior draws.

The estimate has two kinds of error, reported separately. The NSE is its Monte Carlo
error, with the autocorrelation of the chains taken into account. The smoothing bias comes
from the bandwidth: the expected kernel estimate is the density convolved with the kernel,
which lowers peaks and raises troughs. The result reports `sensitivity`, the log density
estimate at bandwidth ``h/2`` minus the log density estimate at ``2h``. Since the bias
grows as ``h^2``, the
bias of the log density estimate at ``h`` is about ``-\mathrm{sensitivity}/3.75``. It also
reports `kish`, the effective number of draws under the kernel; the NSE understates the
error when it is small.
The [Diagnostics](diagnostics.md) page gives the flags built on these.

## A worked example

Twenty observations from ``N(\mu, 1)`` with prior ``\mu \sim N(0, 1)``, and the null
``\mu = 0``. The posterior is normal, so the Savage-Dickey ratio has a closed form, and it
equals the ratio of the two models' evidences:

```@example sd
using BayesFactors, Distributions, LinearAlgebra, StableRNGs

rng = StableRNG(1)
n = 20
y = 0.3 .+ randn(rng, n)
v = 1 / (n + 1)                    # posterior variance of μ
m = v * sum(y)                     # posterior mean of μ
exact = logpdf(Normal(0, 1), 0.0) - logpdf(Normal(m, sqrt(v)), 0.0)

# The same number from the two evidences: y ~ N(0, I + 11ᵀ) under M₁, N(0, I) under M₀.
evidences = logpdf(MvNormal(zeros(n), I + ones(n, n)), y) - logpdf(MvNormal(zeros(n), I), y)
(exact, evidences)
```

Four chains of 1000 posterior draws of ``\mu``, drawn exactly here:

```@example sd
draws = rand(rng, Normal(m, sqrt(v)), 1_000, 4)
sd = savagedickey(draws, Normal(0, 1), 0.0)
```

```@example sd
(estimate = logbf(sd), exact, error = logbf(sd) - exact, nse = nse(sd))
```

The printout gives the log Bayes factor with its NSE, then the two log densities at
``\theta_0``, the prior's exact value and the posterior's estimate. The last two lines
describe the kernel estimate: the number of draws, the scale, the bandwidth, the effective
number of draws under the kernel, and the log density estimate at ``h/2`` minus that at
``2h``.

With prior draws in place of the prior, both densities are estimated and the NSE grows:

```@example sd
prior_draws = rand(rng, Normal(0, 1), 20_000)
sd2 = savagedickey(draws, prior_draws, 0.0; support = (-Inf, Inf))
```

For a heavy-tailed prior with a sharp peak at ``\theta_0``, such as a Cauchy prior centred
on the null, the default bandwidth is too wide for the prior draws. With 20000 draws from a
Cauchy prior the bias at the centre was about twice the NSE, and the `:prior_smoothing` flag
does not always fire. Use the exact prior when there is one, or pass half the default
bandwidth, `prior_bandwidth = sd2.prior.bandwidth / 2` from a first run.

## Null values in the tail of the posterior

The ratio needs posterior draws near ``\theta_0``. When the data are far from the null,
the posterior density at ``\theta_0`` is tiny and few draws, or none, land near it. With
fewer than 30 effective draws under the kernel the `:kish` flag fires, because the NSE then
understates the error. If no draw lies within 4 bandwidths of ``\theta_0`` on the
unconstrained scale, the estimate fails: `logbf` and `nse` are `NaN`, and the reason is in
`failure`. Bridge sampling of the two models has no such limit.
