# Comparing models

The Bayes factor of model ``M_1`` over model ``M_2`` is the ratio of their evidences,

```math
\mathrm{BF}_{12} = \frac{p(y \mid M_1)}{p(y \mid M_2)},
```

and it turns prior odds into posterior odds: ``p(M_1 \mid y) / p(M_2 \mid y) =
\mathrm{BF}_{12} \cdot p(M_1) / p(M_2)``. [KassRaftery1995](@citet) review its use and
interpretation. The package computes both from evidences, on the log scale, and carries
the numerical standard error of each evidence into the result.

## Bayes factors

[`bayesfactor(e1, e2)`](@ref bayesfactor) takes two evidences, from
[`bridgesampling`](@ref) or given directly as [`LogEvidence`](@ref), and returns
``\log \widehat{\mathrm{BF}}_{12} = \hat\ell_1 - \hat\ell_2`` with numerical standard error
``\sqrt{\mathrm{nse}_1^2 + \mathrm{nse}_2^2}``. The evidences below are those of the
[Turing models](turing.md) page, rounded.

```@example compare
using BayesFactors
e0 = LogEvidence(-41.7849, 0.0015)   # null model
e1 = LogEvidence(-42.3407, 0.0025)   # alternative
bf = bayesfactor(e1, e0; models = ("alt", "null"))
```

The first line gives the log Bayes factor with its NSE. The second gives the Bayes factor
with the interval ``\exp(\log \widehat{\mathrm{BF}} \pm 1.96\,\mathrm{nse})``, which
accounts for numerical error only. [`logbf`](@ref) and [`nse`](@ref) return the two
numbers, and `inv` turns the comparison around, with the same NSE:

```@example compare
logbf(bf), nse(bf), logbf(inv(bf)), inv(bf).models
```

A Bayes factor outside the range of `Float64` is printed as a power of ten, computed from
the log Bayes factor, so it is never lost. The default tests produce Bayes factors with no
Monte Carlo error; they print a `deterministic error` line instead of the interval, for
the error of the quadrature on the log scale (see [Default tests](tests.md)). The
two kinds of error are never added together.

A failed bridge sampling estimate, whose log evidence is `NaN`, is an `ArgumentError` that
repeats the reason for the failure. A log evidence of `+Inf` is an error, and so is an NSE
that is `NaN` or infinite. A log evidence of
`-Inf` (a model that gives the data probability zero) is allowed and gives a Bayes factor of
0 or `Inf`; two of them are an error.

## Flags in the results

A bridge sampling estimate records the diagnostics that fired in its `flags` field (see
[Diagnostics](diagnostics.md)). `bayesfactor` carries them into the result: `bf.flags`
holds the flags of the two estimates, in the order of the models, and the printed result
gets a line `flags (name): ...` for each model whose estimate has any. `inv` swaps them
with the models. A [`LogEvidence`](@ref) has no flags, and a result without flags prints
as above. `bayesfactor` also emits one warning that names the flagged models and their
flags; `warn = false` silences it, and the flags are recorded either way.
[`posterior_probabilities`](@ref) does the same: `p.flags` is a named tuple with one
vector of flags per model, and a model's flags are printed on its line.

## Posterior model probabilities

[`posterior_probabilities`](@ref) takes any number of models as a named tuple and returns
their posterior probabilities,

```math
p(M_k \mid y) = \frac{p(y \mid M_k)\, \pi_k}{\sum_j p(y \mid M_j)\, \pi_j},
```

computed as a softmax of ``\hat\ell_k + \log \pi_k`` in log space, with the log evidences
centred at their maximum before the log prior probabilities are added, so that log evidences
of any magnitude are handled without overflow or loss of precision. The prior probabilities
``\pi_k`` are equal by default.

```@example compare
p = posterior_probabilities((; alt = e1, null = e0))
```

`prior` sets the prior probabilities: a named tuple with the same names in any order, or a
vector or tuple in the order of the models. The weights must be positive and finite and
are normalised to sum to one, so they can be given as prior odds. Prior odds of 1 to 3
against the alternative:

```@example compare
p = posterior_probabilities((; alt = e1, null = e0); prior = (; alt = 1, null = 3))
```

`p[:alt]` and `p[1]` give a probability, and `keys(p)`, `values(p)`, `pairs(p)` and
`haskey(p, :alt)` work as for a named tuple of the probabilities. The fields
`probabilities`, `nse`, `prior`, `logevidence` and `logevidence_nse` are named tuples in
the order of the models:

```@example compare
p[:alt], p.nse.alt, p.prior
```

The NSE of each probability comes from the first-order delta method,

```math
\mathrm{Var}(\hat p_k) \approx \hat p_k^2 \Big[ (1 - \hat p_k)^2\, \mathrm{nse}_k^2
  + \sum_{j \ne k} \hat p_j^2\, \mathrm{nse}_j^2 \Big],
```

which follows from ``\partial p_k / \partial \ell_j = p_k (\delta_{kj} - p_j)``. The
approximation is linear in the log evidences, so it is poor when an NSE is large; a warning
is printed when any NSE exceeds 0.5. `warn = false` silences it, along with the warning
about flags.

## Independence of the estimates

Both error formulas assume that the evidence estimates are independent. That holds when
each comes from its own posterior draws and its own proposal draws. Each call to
[`bridgesampling`](@ref) takes its proposal draws from the random number generator it is
given, so passing the same generator to every call, as on the [Turing models](turing.md)
page, keeps them independent. Re-creating a generator with the same seed for each call
reuses the same normal variates, and two estimates that share draws can be correlated.
The NSE of their difference is then wrong, in either direction.

## What the numerical error covers

The NSE is the Monte Carlo standard deviation of the estimate: the spread that new draws,
from the same posterior and the same proposal, would produce. It is a statement about the
computation, given the model, the data and draws that represent the posterior. It does not
cover:

- draws that do not represent the posterior: chains that have not converged, a mode that no
  chain found, or draws from another model or data set;
- a log density that is wrong, for example one without a normalising constant (see
  [Bridge sampling](bridgesampling.md));
- the choice of prior.

The last point matters more for Bayes factors than for posterior summaries. The evidence
averages the likelihood over the prior, so a prior that spreads its mass over values the
data rule out lowers the evidence, even when the posterior hardly changes. For a point null
against an alternative with prior scale ``r``, the Bayes factor for the alternative goes to
0 as ``r`` grows, for fixed data. The JZS t-test shows the effect on one data set,
``t = 2.5`` with 20 observations, as the scale of the Cauchy prior on the effect size goes
from R's `"medium"` to 10:

```@example compare
[(rscale = round(r; digits = 4), logbf = round(logbf(ttestbf(; t = 2.5, n1 = 20, rscale = r)); digits = 3))
 for r in (√2 / 2, 1.0, √2, 10.0)]
```

The Bayes factor moves from 2.7 in favour of the alternative to 3.3 in favour of the null.
None of this appears in the NSE, which is zero here. Report the prior with the Bayes
factor, and when the prior scale is not fixed by the problem, report the Bayes factor for
more than one scale.
