# AGENTS.md

Instructions for coding agents working in this repository.

## What this is

A Julia package: marginal likelihoods by bridge sampling, Bayes factors and posterior
model probabilities, and default Bayesian tests.

Scope, status and the technical specification live in `PLAN.md` while the package is
being built. Read it before starting. Do not copy plan details into this file.

## Keeping PLAN.md current

- Every pull request that finishes, changes or drops a planned item updates `PLAN.md`
  in the same pull request.
- If the code and `PLAN.md` disagree, fix one of them in that pull request and say
  which in the description.
- The final pull request before the first release deletes `PLAN.md`.

## Commands

Run from the repository root.

- Core tests: `julia --project -e 'using Pkg; Pkg.test()'`
- Turing tests, once per clone: `julia --project=test/turing -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`
- Turing tests: `julia --project=test/turing test/turing/runtests.jl`
- FlexiChains 0.7 tests: the same two commands with `test/flexichains07`.
- Format: `julia -e 'using JuliaFormatter; format(".")'`, with JuliaFormatter 2 in the
  default environment. CI uses JuliaFormatter 2.
- Docs, once per clone: `julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`
- Docs: `julia --project=docs docs/make.jl`

On newer Julia versions (seen on 1.13.5), `Pkg.develop(path=...)` writes a `[sources]`
section into the environment's `Project.toml`. Do not commit it.

If a command here does not match the repository, fix this file in the same pull
request.

## Hard constraints

- Julia floor is 1.10. Do not use `[sources]`, workspaces or the `public` keyword.
- The core depends only on the LogDensityProblems interface. Nothing in `src/` may
  load Turing, DynamicPPL or FlexiChains. All Turing support lives in `ext/`.
- No Bijectors and no KernelDensity as dependencies.
- Do not add, remove or loosen a dependency without the owner's approval. Add a
  dependency to `Project.toml` in the pull request whose code first uses it.
- Every dependency, weak dependency and test dependency has an upper-bounded
  `[compat]` entry.
- R never runs in CI. R reference values come from `test/fixtures/`, produced by a
  script that a person runs by hand.

## Clean-room rule

R's `bridgesampling` and `BayesFactor` packages are GPL. Do not copy, translate or
paraphrase their code, and do not borrow code from other bridge sampling packages.
Write from the papers:

- Meng and Wong (1996), Statistica Sinica 6, 831-860
- Frühwirth-Schnatter (2004), Econometrics Journal 7, 143-167
- Gronau et al. (2017), Journal of Mathematical Psychology 81, 80-97
- Rouder et al. (2009), Psychonomic Bulletin and Review 16, 225-237
- Ly, Verhagen and Wagenmakers (2016), Journal of Mathematical Psychology 72, 19-32

Reading the R sources to learn a default value or observe behaviour is fine. Numbers
produced by running R are fine as test fixtures.

## Numerics

- Work in log space. Never exponentiate a raw log density.
- Monte Carlo error and deterministic error (quadrature) are separate quantities.
  Never add them or store one in the other's field.
- A failed estimate is `NaN` with a recorded reason. Never return a plausible number
  from a degenerate input.

## Tests

- Stochastic tests use `StableRNGs`. No hard-coded values from a random stream.
- Accuracy assertions have the form `abs(estimate - exact) <= 5 * nse + floor`, plus
  an upper bound on `nse`, so an inflated error cannot make a test pass.
- Do not validate an estimator only against a target that its proposal matches
  exactly. Use a deliberately mismatched proposal as well.
- Each diagnostic has a test in which it fires and a test in which it stays quiet.
- `Aqua.test_all` must pass.

## Style

- JuliaFormatter, Blue style. CI checks formatting.
- Every exported name has a docstring. Documenter runs with `checkdocs = :exports`.
- `show` methods use `round(x; sigdigits = n)`. Do not add Printf.
- README and docs prose is plain and short. No marketing language.
- Docs pages cite papers with DocumenterCitations: the entry goes in `docs/src/refs.bib`
  and the text uses `[Key](@cite)` or `[Key](@citet)`. The reference list is the
  `@bibliography` block in `docs/src/method.md`. Docstrings cite in plain text, such as
  "Rouder et al. (2009)", because the REPL would show the link markup.

## Git and pull requests

- One branch and one pull request per milestone in `PLAN.md`. Do not push to `main`.
- Commit subjects are imperative and under 72 characters.
- No AI attribution anywhere: no co-author trailers, no generated-by lines in commits,
  pull request descriptions, README or docs.
- Do not create tags or releases. TagBot creates them after registration.
- Do not post the Registrator comment. The owner does that.
- Use the authenticated `gh` CLI for GitHub operations.
