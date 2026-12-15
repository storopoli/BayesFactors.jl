# Method

## Bridge sampling

### The identity

Let ``q(\theta) = p(y \mid \theta)\, p(\theta)`` be the unnormalised posterior on the scale
of the draws, log-Jacobian included, so that ``p(y) = \int q(\theta)\, d\theta`` and the
posterior is ``p(\theta \mid y) = q(\theta) / p(y)``. For a proposal density ``g`` and any
function ``h`` with ``0 < \int q\, g\, h\, d\theta < \infty``,

```math
p(y) = \frac{\mathrm{E}_g\big[q(\theta)\, h(\theta)\big]}
            {\mathrm{E}_{p(\theta \mid y)}\big[g(\theta)\, h(\theta)\big]},
```

because the numerator is ``\int q g h`` and the denominator is ``\int q g h / p(y)`` (Meng
and Wong 1996). The identity holds for any ``g`` and ``h``, including a ``g`` with mass
outside the support of ``q``. Replacing the two expectations by sample means over ``N_2``
proposal draws ``\tilde\theta_j \sim g`` and ``N_1`` posterior draws ``\theta_i`` gives a
consistent estimator.

### The iterative estimator

Meng and Wong (1996) show that, for independent draws, the bridge function with the
smallest asymptotic relative error is

```math
h(\theta) \propto \frac{1}{s_1\, q(\theta) + s_2\, p(y)\, g(\theta)},
\qquad s_1 = \frac{N_1}{N_1 + N_2},\quad s_2 = 1 - s_1 .
```

It contains the unknown ``p(y)``, so the estimate is iterated. With the ratios
``l_{1i} = q(\theta_i) / g(\theta_i)`` at the posterior draws and ``l_{2j} =
q(\tilde\theta_j) / g(\tilde\theta_j)`` at the proposal draws,

```math
\hat p(y)^{(t+1)} =
  \frac{\frac{1}{N_2} \sum_{j=1}^{N_2} \dfrac{l_{2j}}{s_1 l_{2j} + s_2\, \hat p(y)^{(t)}}}
       {\frac{1}{N_1} \sum_{i=1}^{N_1} \dfrac{1}{s_1 l_{1i} + s_2\, \hat p(y)^{(t)}}} .
```

Gronau et al. (2017) describe the method with a normal proposal fitted to posterior
draws.

The package runs the iteration in log space. With ``x_{1i} = \log l_{1i} - l^*``,
``x_{2j} = \log l_{2j} - l^*``, the centre ``l^*`` the median of the ``\log l_{1i}``, and
``\rho = \log \hat p(y) - l^*``, one step is ``\rho \leftarrow F(\rho)``,

```math
F(\rho) = \log \frac{1}{N_2} \sum_j \frac{e^{x_{2j}}}{s_1 e^{x_{2j}} + s_2 e^{\rho}}
        - \log \frac{1}{N_1} \sum_i \frac{1}{s_1 e^{x_{1i}} + s_2 e^{\rho}},
```

with every sum computed by `logsumexp`, starting from ``\rho = 0``. The log evidence is
``\rho + l^*`` at the fixed point. The iteration stops when ``\lvert F(\rho) - \rho \rvert``
falls below `tol`.

The derivative of each log-sum with respect to ``\rho`` is minus a weighted mean of
``s_2 e^\rho / (s_1 e^{x} + s_2 e^\rho) \in (0, 1)``, so ``F'(\rho)`` is the difference of
two numbers in ``(0, 1)`` and lies in ``(-1, 1)``. Hence ``F(\rho) - \rho`` is strictly
decreasing and has at most one root. When every ``x_{1i}`` is finite and at least one
``x_{2j}`` is finite, ``F`` is bounded and the root exists. Since ``\lvert F' \rvert < 1``,
each step moves the iterate closer to the root, and the iteration converges from any
starting value. After `maxiter` steps the package switches to bisection on
``F(\rho) - \rho`` as a safeguard. A proposal draw with ``q = 0`` has ``x_{2j} = -\infty``
and contributes nothing; if every proposal draw has ``q = 0``, ``F \equiv -\infty`` and the
estimate fails.

### The proposal and the weights

The proposal is a multivariate normal with the mean and covariance of the fitting draws:
by default the first half of every chain, while the second half goes into the estimator.
Fitting and evaluating on separate draws keeps the proposal independent of the draws in the
estimator, apart from the dependence within a chain.

For correlated draws, the package replaces ``N_1`` in ``s_1`` by an effective number
``N_{1e}``, the median over parameters of the basic effective sample size of the draws in
the estimator, capped at ``N_1``:

```math
s_1 = \frac{N_{1e}}{N_{1e} + N_2}.
```

This is a heuristic. The estimator is consistent for any ``s_1 \in (0, 1)``, since the
identity holds for any bridge function; the weight affects only its variance. `ess = false`
uses ``N_1``.

### The numerical standard error

Write ``\hat p(\theta \mid y) = q(\theta) / \hat p(y)`` and

```math
\begin{aligned}
f_1 &= \frac{\hat p(\tilde\theta \mid y)}{s_1 \hat p(\tilde\theta \mid y) + s_2 g(\tilde\theta)}
  && \text{at the proposal draws } \tilde\theta, \\
f_2 &= \frac{g(\theta)}{s_1 \hat p(\theta \mid y) + s_2 g(\theta)}
  && \text{at the posterior draws } \theta.
\end{aligned}
```

Following Frühwirth-Schnatter (2004), the relative mean squared error of ``\hat p(y)`` is
approximately

```math
\mathrm{RE}^2 = \frac{\widehat{\mathrm{Var}}(f_1)}{N_2\, \overline{f_1}^{\,2}}
              + \frac{\mathrm{MCSE}(\overline{f_2})^2}{\overline{f_2}^{\,2}},
```

where the first term is for the independent proposal draws, and the second for the
posterior draws, whose Monte Carlo standard error ``\mathrm{MCSE}`` comes from
MCMCDiagnosticTools on the `(draws, chains)` layout, so that autocorrelation is taken into
account. The NSE of ``\log \hat p(y)`` is ``\sqrt{\mathrm{RE}^2}``, by the delta method.
Both terms are unchanged when every ``f_1``, or every ``f_2``, is multiplied by the same
constant, so the package computes ``\log f_1`` and ``\log f_2`` and subtracts the largest
value of each before exponentiating. Far from the posterior the terms would otherwise
underflow. An NSE that is still not finite fails the estimate.
The two terms are added because the proposal draws are independent of the posterior draws.
The formula treats the fitted proposal as fixed. In the package's tests, the NSE is
checked against the spread of the estimate over replications with new draws.

### Diagnostics

The overlap is the mean of ``2 \hat p / (\hat p + g)`` over the proposal draws, with equal
weights, an estimate of ``\int 2pg/(p + g)\, d\theta``. With the iteration's weights it
would tend to 1 as ``s_1 \to 0``, whatever the overlap. The weight share is the largest
term's share of the numerator or the denominator sum at the fixed point. The per-chain
estimates run the iteration on one chain's posterior draws with all the proposal draws, and
``\mathrm{chain\_discrepancy} = \max_j \lvert \hat\ell_j - \hat\ell \rvert /
\mathrm{nse}_j``, `NaN` when some ``\hat\ell_j`` or ``\mathrm{nse}_j`` is not finite.
R-hat is the rank-normalised split R-hat of MCMCDiagnosticTools; `rhat_max` is its largest
value over the parameters where it is not `NaN`. Each comparison with a threshold is written
so that `NaN` fires the flag, except for `chain_discrepancy` with one chain, where it is not
defined.

### Comparison with R

The test suite compares the estimate with `bridge_sampler` from R's bridgesampling package
(version 1.2.1, R 4.5.3, `method = "normal"`) on five models: a normal regression with
known variance, a gamma-Poisson model, a zero-inflated Poisson model, a logistic regression
with four coefficients, and a hierarchical normal model with seven parameters. Both get the
same posterior draws, 4 chains of 1000 made in R and stored with the tests, and R is run 30
times with new proposal draws. The largest difference between the package's estimate and
the mean of R's runs was 0.0042 on the log scale, 0.87 times the package's NSE. Four of
the models have a known evidence, from a closed form or a quadrature; the largest
difference from it was 0.0046 for the package and 0.0063 for R.

## Savage-Dickey

For a parameter ``\theta`` with null value ``\theta_0`` and other parameters ``\psi``, the
evidence of ``M_0`` is ``p(y \mid M_0) = \int p(y \mid \theta_0, \psi)\, p_0(\psi)\,
d\psi``. Writing the likelihood through Bayes' theorem under ``M_1`` gives

```math
\frac{p(y \mid M_0)}{p(y \mid M_1)}
 = \frac{p(\theta_0 \mid y, M_1)}{p(\theta_0 \mid M_1)}
   \;\mathrm{E}\!\left[\frac{p_0(\psi)}{p_1(\psi \mid \theta_0)}
   \,\middle|\, \theta_0, y, M_1\right],
```

the generalisation of Verdinelli and Wasserman (1995). When ``p_0(\psi) = p_1(\psi \mid
\theta_0)`` the expectation is 1, and the Bayes factor is the ratio of the posterior to the
prior density of ``\theta`` at ``\theta_0`` (Dickey 1971). [`savagedickey`](@ref) returns its
inverse, ``\mathrm{BF}_{10}``.

The posterior density at ``\theta_0`` is a Gaussian kernel estimate on an unconstrained
scale ``u = u(\theta)``, mapped back with the Jacobian:

```math
\hat p(\theta_0 \mid y) = \lvert u'(\theta_0) \rvert\, \frac{1}{n h}
  \sum_{i=1}^{n} \phi\!\left(\frac{u(\theta_i) - u(\theta_0)}{h}\right),
```

with ``\phi`` the standard normal density, ``n`` the number of draws over all chains, and
``h = 0.9 \min(s, \mathrm{IQR}/1.34)\, n^{-1/5}`` computed from the ``u(\theta_i)``. The
NSE of ``\log \hat p`` is ``\mathrm{MCSE}(\bar k)/\bar k`` with ``k_i = \phi((u(\theta_i) -
u(\theta_0))/h)``, again on the `(draws, chains)` layout. The constants ``1/h``, the
normalisation of ``\phi`` and the Jacobian cancel in that ratio. With prior draws, the prior
density is estimated the same way, and the NSE of the log Bayes factor is the root sum of
squares of the two NSEs.

The expected kernel estimate is the density convolved with the kernel, and its bias is
approximately proportional to ``h^2``. The reported sensitivity is ``\Delta =
\log\hat p_{h/2} - \log\hat p_{2h}``. If the bias of ``\log \hat p_h`` is ``c h^2``, then
``\Delta \approx c h^2 (1/4 - 4) = -3.75\, c h^2``, so the bias at ``h`` is about
``-\Delta / 3.75``. The Kish number ``(\sum k_i)^2 / \sum k_i^2`` is the effective number
of draws under the kernel.

The expected kernel estimate at ``\theta_0`` tends, as ``h \to 0``, to the mean of the
density's left and right limits there. That equals the density only where the density is
continuous, which is why both densities must be continuous at ``\theta_0``.

## Default tests

Each log Bayes factor is the log of a one-dimensional integral ``\int \exp f(u)\, du``
over the real line, plus terms in closed form. The package locates every local maximum of
``f``, and on each side of each one the points where ``f`` has fallen below the maximum by
``1/4, 1, 2, 4, \dots, 256`` and 750. These are the breakpoints of an adaptive
Gauss-Kronrod quadrature (QuadGK) of ``\exp(f - \max f)`` with relative tolerance
``10^{-12}``, over the finite interval between the outermost points, beyond which the
integrand underflows. The curvature at the mode is not used for the scale: where ``f`` has
a plateau or a shoulder, a scale from the curvature is far too narrow, and a quadrature on
that scale misses the mass and reports a small error for the part it found. The integral
is computed a second time with every other breakpoint and the 9-point instead of the
7-point Gauss rule.

The reported `abserr` is the larger of the first quadrature's estimate of its relative
error and the relative difference of the two quadratures, which is the error of the log,
plus 4 machine epsilons times the sum of the absolute values of the terms that make up the
log integrand and the constants, at the largest over the points that carry the mass, for
the rounding in large terms. An integral that is not finite and positive, or with an error
above ``10^{-8}``, is an error.

Inputs are converted to `Float64` before they are checked, so that a value of another type
that is finite but outside the range of `Float64`, or a probability that rounds to 0 or 1,
is an error rather than an infinite or degenerate input.

### JZS t-test

With effect size ``\delta \mid g \sim N(0, g r^2)`` and ``g \sim
\mathrm{InverseGamma}(1/2, 1/2)``, so that ``\delta \sim \mathrm{Cauchy}(0, r)``, and the
prior ``1/\sigma^2`` on the variance under both hypotheses (Rouder et al. 2009),

```math
\mathrm{BF}_{10} =
\frac{\displaystyle\int_0^\infty (1 + N g r^2)^{-1/2}
      \left(1 + \frac{t^2}{(1 + N g r^2)\,\nu}\right)^{-(\nu+1)/2}
      (2\pi)^{-1/2} g^{-3/2} e^{-1/(2g)}\, dg}
     {\left(1 + t^2/\nu\right)^{-(\nu+1)/2}},
```

with ``N = n`` and ``\nu = n - 1`` for one sample or paired differences, and ``N = n_1 n_2
/ (n_1 + n_2)``, ``\nu = n_1 + n_2 - 2`` for two samples, both computed in floating point
so that ``n_1 n_2`` cannot overflow. The integral is taken over ``\log g``. For few degrees
of freedom with a large ``t`` or a small ``r`` the integrand has two modes, one near
``g = 1`` from the prior and one at large ``g`` from the likelihood; the package scans an
interval that contains every stationary point and makes each local maximum a breakpoint.
For ``n = 2`` and large ``t`` the integrand is nearly flat from ``g \approx 1`` to
``g \approx t^2``; its derivative is written without cancellation so that the sign
changes found by the scan are real ones. The computation uses ``\log \lvert t \rvert``, so
every finite ``t`` can be used.

From data, ``t`` is computed from the exact differences of the stored values from
``\mu_0`` (one sample), between pairs (paired), or from the first value (two samples), each
held as a rounded difference and its rounding error. The values are scaled by a power of 2
and the deviations from the mean are scaled again before they are squared, so multiplying
the data by a constant changes the result only through the rounding of the scaled values,
and nothing overflows or underflows; the sum of squares is corrected for the rounding of
the mean.

For ``n = 2`` (``N = 2``, ``\nu = 1``) and ``r = \sqrt{2}/2``, so that ``N r^2 = 1``,
substituting ``x = g^{-1/2}`` gives, with ``A = 1 + t^2``,

```math
\mathrm{BF}_{10} = \sqrt{2/\pi} \int_0^\infty
  \frac{A x \sqrt{1 + x^2}}{1 + A x^2} e^{-x^2/2}\, dx,
```

which the tests evaluate in `BigFloat` up to the largest finite ``t``.

### Proportion test

With ``\lambda = \mathrm{logit}(p) \sim \mathrm{Logistic}(\mathrm{logit}(p_0), r)``,

```math
\mathrm{BF}_{10} =
\frac{\displaystyle\int_{-\infty}^{\infty}
      \binom{n}{y} \sigma(\lambda)^{y}\, \sigma(-\lambda)^{n-y}\,
      \mathrm{Logistic}\big(\lambda; \mathrm{logit}(p_0), r\big)\, d\lambda}
     {\binom{n}{y} p_0^{y} (1 - p_0)^{n-y}},
```

with ``\sigma`` the logistic function. The integral is taken over ``z = (\lambda -
\mathrm{logit}(p_0))/r``, which has the standard logistic distribution under the prior, so
that a small ``r`` does not make the peak narrower than the spacing of `Float64` values
near ``\mathrm{logit}(p_0)``. The log integrand is concave, so it has one mode.
``\mathrm{logit}(p_0)`` is computed as ``\log p_0 - \log(1 - p_0)``, finite for subnormal
``p_0``. At ``p_0 = 1/2`` and ``r = 1``, ``\sigma(\lambda)`` is uniform on ``(0, 1)`` under
the prior, and ``\mathrm{BF}_{10} = 2^n B(y + 1, n - y + 1)``. For any ``p_0`` at ``r =
1``, with ``\alpha = p_0/(1 - p_0)``, one success in one trial gives ``\mathrm{BF}_{10} =
(\alpha - 1 - \log \alpha)/((1 - \alpha)^2 (1 - p_0))``.

### Correlation test

With ``(\rho + 1)/2 \sim \mathrm{Beta}(1/\kappa, 1/\kappa)`` and Jeffreys priors on the
means and standard deviations, the Bayes factor depends on the sample correlation ``r`` and
the sample size ``n`` (Ly, Verhagen and Wagenmakers 2016, eq. 25):

```math
\mathrm{BF}_{10} =
\frac{2^{1 - 2/\kappa} \sqrt{\pi}}{B(1/\kappa, 1/\kappa)}
\frac{\Gamma\!\left(\frac{n + 2/\kappa - 1}{2}\right)}{\Gamma\!\left(\frac{n + 2/\kappa}{2}\right)}
\; {}_2F_1\!\left(\frac{n-1}{2}, \frac{n-1}{2}; \frac{n + 2/\kappa}{2}; r^2\right).
```

By the duplication formula ``B(\alpha, \alpha) = 2^{1 - 2\alpha} B(\alpha, 1/2)``, the
constant is ``B(c - 1/2, 1/2) / B(1/\kappa, 1/2)``, with ``c = (n + 2/\kappa)/2``. The
printed form is a difference of terms of size ``1/\kappa`` that cancel to leading order,
which loses all precision for a small ``\kappa``; this one has no such terms.

With ``a = (n - 1)/2``, the hypergeometric function is bounded on ``[0, 1]`` when
``c > 2a``, that is ``n < 2/\kappa + 2``. When ``c < 2a``, Euler's transformation
``{}_2F_1(a, a; c; z) = (1 - z)^{c - 2a}\, {}_2F_1(c - a, c - a; c; z)`` gives a bounded
function. At ``c = 2a`` neither form is bounded: the function is zero-balanced and grows
like ``\log(1/(1 - z))`` as ``z \to 1``, and the log integrand below is flat over a range
of length ``\log(1/(1 - z))``. Either way it is ``{}_2F_1(\beta, \beta; c; z)`` with
``\beta = \min(a, c - a)``, computed from Euler's integral

```math
{}_2F_1(\beta, \beta; c; z) = \frac{1}{B(\beta, c - \beta)}
  \int_0^1 t^{\beta - 1} (1 - t)^{c - \beta - 1} (1 - z t)^{-\beta}\, dt,
```

after the substitution ``t = \sigma(w)``, which makes the log integrand concave. The
package works with ``\log(1 - r^2)`` rather than ``r``. At ``r = 0`` the hypergeometric
function is 1 and there is no integral. At ``\lvert r \rvert = 1`` the series converges only
for ``c > 2a``, to Gauss's ``\Gamma(c)\Gamma(c - 2a)/\Gamma(c - a)^2``, which the package
uses directly; otherwise the Bayes factor is infinite. ``c - 2a = (1 - \kappa(n/2 -
1))/\kappa`` is computed with a fused multiply-add, and a scale within 4 machine epsilons
of ``2/(n - 2)``, such as the `Float64` nearest 1/3 at ``n = 8``, is taken to be on the
boundary, so that the result does not depend on the last bit of the scale.

From data, ``1 - r^2`` is the squared length of the residual of one centred vector,
scaled to unit length, on the other, which keeps its relative accuracy as ``\lvert r
\rvert \to 1``. Below ``10^{-3}`` it is computed exactly from the stored values in integer
arithmetic: each vector is a vector of integers times a power of 2, and ``1 - r^2 =
(S_{xx} S_{yy} - S_{xy}^2)/(S_{xx} S_{yy})`` with ``S_{xy} = n \sum x_i y_i - \sum x_i
\sum y_i``. So only points exactly on a line give ``\lvert r \rvert = 1``. In the summary
form, ``1 - r^2`` is computed in the precision of ``r`` before conversion to `Float64`.

## References

- Dickey (1971), Annals of Mathematical Statistics 42, 204-223.
- Frühwirth-Schnatter (2004), Econometrics Journal 7, 143-167.
- Gronau et al. (2017), Journal of Mathematical Psychology 81, 80-97.
- Kass and Raftery (1995), Journal of the American Statistical Association 90, 773-795.
- Ly, Verhagen and Wagenmakers (2016), Journal of Mathematical Psychology 72, 19-32.
- Meng and Wong (1996), Statistica Sinica 6, 831-860.
- Rouder et al. (2009), Psychonomic Bulletin and Review 16, 225-237.
- Verdinelli and Wasserman (1995), Journal of the American Statistical Association 90,
  614-618.
