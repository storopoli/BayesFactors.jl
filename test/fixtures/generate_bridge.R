# Reference values from R's bridgesampling package for test/rbridge.jl.
#
# Run by hand from the repository root:
#
#     Rscript test/fixtures/generate_bridge.R
#
# It writes test/fixtures/bridgesampling_r.toml. CI never runs R.
#
# For each model the script draws from the posterior in R with a fixed seed (exact sampling
# where the posterior is known, a Gibbs or random-walk Metropolis sampler where it is not),
# rounds the draws to `sig` significant digits, and passes the rounded draws to
# bridge_sampler with the matrix interface, `method = "normal"` and `repetitions = reps`.
# The file holds the data, the draws exactly as R used them (parameter by parameter, chains
# one after the other), the bounds, and every repetition's log marginal likelihood, so the
# Julia tests do not depend on R's random number generator.
#
# bridge_sampler takes the log posterior on the scale of the parameters and applies its
# own transform for the bounds in `lb` and `ub`. The Julia tests write their transforms
# by hand (log for a lower bound of 0, logit for (0, 1)); the evidence does not depend on
# the transform.
#
# R's error measures are kept as metadata only: `mcse_logml` per repetition, the
# `error_measures` of the repetitions (min, max, IQR), and `re2`, `cv` and `percentage`
# from one further call with `repetitions = 1` (`single_logml` is that call's estimate).
# The tests do not use them.
#
# `reference_logml` is the log evidence by another route: a closed form, a finite sum, or
# a quadrature over one parameter after integrating out the others in closed form. Models
# with no such route have none. `check_logpost` is R's log posterior at the first
# `ncheck` draws, on the scale of the parameters, for checking that the Julia model is the
# same function.
#
# Running the script twice on the same day gives a byte-identical file.

suppressPackageStartupMessages(library(bridgesampling))

out_file <- file.path("test", "fixtures", "bridgesampling_r.toml")
seed <- 20261215
sig <- 7
reps <- 30
nchains <- 4
ndraws <- 1000
ncheck <- 5

# Doubles with 17 significant digits, always with a decimal point or an exponent, so that
# TOML reads them as floats.
fmt <- function(v, digits = 17) {
  stopifnot(all(is.finite(v)))
  s <- sprintf(paste0("%.", digits, "g"), v)
  ifelse(grepl("[.e]", s), s, paste0(s, ".0"))
}
quote_str <- function(s) {
  s <- gsub("\\\\", "\\\\\\\\", s)
  s <- gsub("\"", "\\\\\"", s)
  paste0("\"", s, "\"")
}
fmt_array <- function(v, digits = 17) paste0("[", paste(fmt(v, digits), collapse = ", "), "]")
fmt_int <- function(v) {
  stopifnot(v == round(v))
  sprintf("%.0f", v)
}
fmt_int_array <- function(v) paste0("[", paste(fmt_int(v), collapse = ", "), "]")
fmt_str_array <- function(v) paste0("[", paste(quote_str(v), collapse = ", "), "]")
# Bounds, with TOML's inf for infinite ones.
fmt_bounds <- function(v) {
  s <- vapply(v, function(x) if (is.finite(x)) fmt(x) else if (x > 0) "inf" else "-inf", "")
  paste0("[", paste(s, collapse = ", "), "]")
}
# A long array over several lines, ten values a line.
fmt_long_array <- function(v, digits) {
  s <- fmt(v, digits)
  rows <- split(s, ceiling(seq_along(s) / 10))
  c("[", paste0(vapply(rows, paste, "", collapse = ", "), ","), "]")
}

# Round to `sig` significant digits: the double nearest to the decimal that goes into the
# file, so that a correctly rounded parser reads back the same number. R's as.numeric is
# not correctly rounded (1 in about 4000 seven-digit decimals came out one unit in the
# last place off), so the value is an integer mantissa divided or multiplied by a power of
# ten, both exact, which IEEE arithmetic rounds correctly.
rounded <- function(x) {
  s <- sprintf(paste0("%.", sig - 1, "e"), x)
  m <- as.numeric(sub("e.*", "", sub(".", "", s, fixed = TRUE)))
  k <- as.integer(sub(".*e", "", s)) - (sig - 1)
  stopifnot(all(abs(m) < 2^53), all(abs(k) <= 22))
  v <- ifelse(k < 0, m / 10^(-k), m * 10^k)
  stopifnot(all(is.finite(v)), all(sprintf(paste0("%.", sig - 1, "e"), v) == s))
  v
}

lines <- character(0)
emit <- function(...) lines <<- c(lines, paste0(...))

# Inverse-gamma log density, shape a and scale b.
dinvgamma_log <- function(x, a, b) a * log(b) - lgamma(a) - (a + 1) * log(x) - b / x

# Log density of N(m, S) at y.
dmvnorm_log <- function(y, m, S) {
  L <- t(chol(S))
  z <- forwardsolve(L, y - m)
  -length(y) / 2 * log(2 * pi) - sum(log(diag(L))) - sum(z^2) / 2
}

# One model. `chains` is a list of draws matrices with named columns, one per chain.
# `data_toml` is a named list of formatted TOML values; `reference` is NULL or a list with
# `value` and `method`.
run_model <- function(index, name, description, sampler, chains, logpost, data, data_toml,
                      lb, ub, reference) {
  X <- do.call(rbind, chains)
  params <- colnames(X)
  X <- apply(X, 2, rounded)
  stopifnot(all(sweep(X, 2, lb, ">")), all(sweep(X, 2, ub, "<")))
  names(lb) <- names(ub) <- params

  set.seed(seed + index)
  bl <- bridge_sampler(samples = X, log_posterior = logpost, data = data, lb = lb, ub = ub,
                       method = "normal", repetitions = reps, cores = 1, silent = TRUE)
  em <- error_measures(bl)
  set.seed(seed + 100 + index)
  b1 <- bridge_sampler(samples = X, log_posterior = logpost, data = data, lb = lb, ub = ub,
                       method = "normal", repetitions = 1, cores = 1, silent = TRUE)
  em1 <- error_measures(b1)
  check <- vapply(seq_len(ncheck), function(i) logpost(X[i, ], data), 0)

  emit("")
  emit("[[model]]")
  emit("name = ", quote_str(name))
  emit("description = ", quote_str(description))
  emit("sampler = ", quote_str(sampler))
  emit("params = ", fmt_str_array(params))
  emit("lb = ", fmt_bounds(lb))
  emit("ub = ", fmt_bounds(ub))
  emit("nchains = ", fmt_int(length(chains)))
  emit("ndraws = ", fmt_int(nrow(chains[[1]])))
  emit("rseed = ", fmt_int(seed + index))
  emit("repetitions = ", fmt_int(reps))
  emit("logml = ", fmt_array(bl$logml))
  emit("niter = ", fmt_int_array(bl$niter))
  emit("mcse_logml = ", fmt_array(bl$mcse_logml))
  emit("logml_mean = ", fmt(mean(bl$logml)))
  emit("logml_median = ", fmt(median(bl$logml)))
  emit("logml_sd = ", fmt(sd(bl$logml)))
  emit("error_min = ", fmt(em$min))
  emit("error_max = ", fmt(em$max))
  emit("error_iqr = ", fmt(em$IQR))
  emit("single_logml = ", fmt(b1$logml))
  emit("single_mcse_logml = ", fmt(b1$mcse_logml))
  emit("single_re2 = ", fmt(em1$re2))
  emit("single_cv = ", fmt(em1$cv))
  emit("single_percentage = ", quote_str(em1$percentage))
  if (!is.null(reference)) {
    emit("reference_logml = ", fmt(reference$value))
    emit("reference_method = ", quote_str(reference$method))
  }
  emit("check_logpost = ", fmt_array(check))
  emit("[model.data]")
  for (k in names(data_toml)) emit(k, " = ", data_toml[[k]])
  emit("[model.draws]")
  for (p in params) {
    a <- fmt_long_array(X[, p], sig)
    emit(p, " = ", a[1])
    for (l in a[-1]) emit(l)
  }
  cat(sprintf("%-14s logml mean %.5f sd %.5f  single %.5f  cv %.4g  ref %s\n", name,
              mean(bl$logml), sd(bl$logml), b1$logml, em1$cv,
              if (is.null(reference)) "none" else sprintf("%.5f", reference$value)))
}

# Random-walk Metropolis: `nchains` chains, normal steps with covariance S, started at
# the rows of `starts`, `burnin` iterations dropped, then every `thin`-th kept.
rwm <- function(logpost, data, S, starts, burnin, thin) {
  L <- t(chol(S))
  d <- ncol(S)
  lapply(seq_len(nrow(starts)), function(j) {
    x <- starts[j, ]
    lx <- logpost(x, data)
    out <- matrix(NA_real_, ndraws, d, dimnames = list(NULL, names(x)))
    acc <- 0
    for (it in seq_len(burnin + ndraws * thin)) {
      y <- x + drop(L %*% rnorm(d))
      names(y) <- names(x)
      ly <- logpost(y, data)
      if (log(runif(1)) < ly - lx) {
        x <- y
        lx <- ly
        acc <- acc + 1
      }
      k <- it - burnin
      if (k > 0 && k %% thin == 0) out[k / thin, ] <- x
    }
    out
  })
}

set.seed(seed)

# ---------------------------------------------------------------------------------------
# 1. Normal linear regression with known variance: y ~ N(X β, σ² I), β ~ N(0, s0² I).
# Three unconstrained coefficients. Exact posterior draws and closed-form evidence.

n <- 30
x1 <- round(rnorm(n), 4)
x2 <- round(runif(n, -1, 1), 4)
Xr <- cbind(1, x1, x2)
sigma <- 1.5
s0 <- 3
y <- round(drop(Xr %*% c(0.8, -1.2, 0.5)) + sigma * rnorm(n), 4)
reg <- list(y = y, x1 = x1, x2 = x2, sigma = sigma, s0 = s0)
logpost_reg <- function(th, data) {
  b <- th[c("b0", "b1", "b2")]
  mu <- b[1] + b[2] * data$x1 + b[3] * data$x2
  sum(dnorm(data$y, mu, data$sigma, log = TRUE)) + sum(dnorm(b, 0, data$s0, log = TRUE))
}
P <- crossprod(Xr) / sigma^2 + diag(3) / s0^2
Vn <- solve(P)
mn <- drop(Vn %*% crossprod(Xr, y) / sigma^2)
Ln <- t(chol(Vn))
chains_reg <- lapply(seq_len(nchains), function(j) {
  Z <- matrix(rnorm(3 * ndraws), 3)
  B <- t(mn + Ln %*% Z)
  colnames(B) <- c("b0", "b1", "b2")
  B
})
ref_reg <- dmvnorm_log(y, rep(0, n), sigma^2 * diag(n) + s0^2 * tcrossprod(Xr))
run_model(1, "regression", "normal linear regression, known variance, 3 coefficients",
          "exact", chains_reg, logpost_reg, reg,
          list(y = fmt_array(y), x1 = fmt_array(x1), x2 = fmt_array(x2),
               sigma = fmt(sigma), s0 = fmt(s0)),
          rep(-Inf, 3), rep(Inf, 3), list(value = ref_reg, method = "closed form"))

# ---------------------------------------------------------------------------------------
# 2. Gamma-Poisson: y_i ~ Poisson(λ), λ ~ Gamma(α, rate β). One positive parameter, lower
# bound 0. Exact posterior draws and closed-form evidence.

y <- rpois(15, 2.5)
gp <- list(y = y, alpha = 3, beta = 2)
logpost_gp <- function(th, data) {
  lam <- th[["lambda"]]
  sum(dpois(data$y, lam, log = TRUE)) + dgamma(lam, data$alpha, data$beta, log = TRUE)
}
chains_gp <- lapply(seq_len(nchains), function(j) {
  matrix(rgamma(ndraws, gp$alpha + sum(y), gp$beta + length(y)), ncol = 1,
         dimnames = list(NULL, "lambda"))
})
S <- sum(y)
ref_gp <- -sum(lfactorial(y)) + gp$alpha * log(gp$beta) - lgamma(gp$alpha) +
  lgamma(gp$alpha + S) - (gp$alpha + S) * log(gp$beta + length(y))
run_model(2, "gamma_poisson", "Poisson counts, gamma prior on the rate", "exact",
          chains_gp, logpost_gp, gp,
          list(y = fmt_int_array(y), alpha = fmt(gp$alpha), beta = fmt(gp$beta)),
          0, Inf, list(value = ref_gp, method = "closed form"))

# ---------------------------------------------------------------------------------------
# 3. Zero-inflated Poisson: y_i = 0 with probability π, otherwise Poisson(λ);
# π ~ Beta(a, b) on (0, 1), λ ~ Gamma(α, rate β) with lower bound 0. Expanding
# (π + (1 − π) e^(−λ))^n0 over the n0 zeros makes the posterior a finite mixture of
# Beta × Gamma products, which gives exact draws and the evidence as a finite sum.

n <- 40
y <- ifelse(runif(n) < 0.3, 0, rpois(n, 2.5))
zip <- list(y = y, a = 2, b = 2, alpha = 2, beta = 0.5)
logpost_zip <- function(th, data) {
  p <- th[["pi"]]
  lam <- th[["lambda"]]
  yy <- data$y
  ll <- sum(ifelse(yy == 0, log(p + (1 - p) * exp(-lam)),
                   log1p(-p) + dpois(yy, lam, log = TRUE)))
  ll + dbeta(p, data$a, data$b, log = TRUE) + dgamma(lam, data$alpha, data$beta, log = TRUE)
}
n0 <- sum(y == 0)
S <- sum(y)
k <- 0:n0
lw <- lchoose(n0, k) + lbeta(zip$a + k, zip$b + n - k) -
  (zip$alpha + S) * log(zip$beta + n - k)
ref_zip <- -sum(lfactorial(y)) - lbeta(zip$a, zip$b) + zip$alpha * log(zip$beta) -
  lgamma(zip$alpha) + lgamma(zip$alpha + S) + max(lw) + log(sum(exp(lw - max(lw))))
w <- exp(lw - max(lw))
chains_zip <- lapply(seq_len(nchains), function(j) {
  kk <- sample(k, ndraws, replace = TRUE, prob = w)
  cbind(pi = rbeta(ndraws, zip$a + kk, zip$b + n - kk),
        lambda = rgamma(ndraws, zip$alpha + S, zip$beta + n - kk))
})
run_model(3, "zip", "zero-inflated Poisson, beta prior on the zero probability", "exact",
          chains_zip, logpost_zip, zip,
          list(y = fmt_int_array(y), a = fmt(zip$a), b = fmt(zip$b),
               alpha = fmt(zip$alpha), beta = fmt(zip$beta)),
          c(0, 0), c(1, Inf), list(value = ref_zip, method = "finite sum"))

# ---------------------------------------------------------------------------------------
# 4. Logistic regression: y_i ~ Bernoulli(logistic(X β)), β_k ~ N(0, s0²), 4 coefficients.
# No closed form. Random-walk Metropolis with the covariance of the Laplace approximation
# scaled by 2.38² / 4, chains started away from the mode.

n <- 80
x1 <- round(rnorm(n), 4)
x2 <- round(rnorm(n), 4)
x3 <- round(runif(n, -1, 1), 4)
eta <- -0.5 + 1.0 * x1 - 0.8 * x2 + 0.6 * x3
y <- as.integer(runif(n) < plogis(eta))
lr <- list(y = y, x1 = x1, x2 = x2, x3 = x3, s0 = 2)
logpost_lr <- function(th, data) {
  b <- th[c("b0", "b1", "b2", "b3")]
  e <- b[1] + b[2] * data$x1 + b[3] * data$x2 + b[4] * data$x3
  sum(dbinom(data$y, 1, plogis(e), log = TRUE)) + sum(dnorm(b, 0, data$s0, log = TRUE))
}
init <- c(b0 = 0, b1 = 0, b2 = 0, b3 = 0)
opt <- optim(init, function(b) -logpost_lr(b, lr), method = "BFGS", hessian = TRUE)
Slr <- solve(opt$hessian)
starts <- t(replicate(nchains, opt$par + 2 * sqrt(diag(Slr)) * rnorm(4)))
colnames(starts) <- names(init)
chains_lr <- rwm(logpost_lr, lr, 2.38^2 / 4 * Slr, starts, burnin = 2000, thin = 5)
run_model(4, "logistic", "logistic regression, normal priors, 4 coefficients",
          "random-walk Metropolis, 2000 burn-in, thinned by 5", chains_lr, logpost_lr, lr,
          list(y = fmt_int_array(y), x1 = fmt_array(x1), x2 = fmt_array(x2),
               x3 = fmt_array(x3), s0 = fmt(lr$s0)),
          rep(-Inf, 4), rep(Inf, 4), NULL)

# ---------------------------------------------------------------------------------------
# 5. Hierarchical normal: y_j ~ N(θ_j, s_j²) with s_j known, θ_j ~ N(μ, τ²),
# μ ~ N(m0, s0²), τ² ~ InvGamma(a, scale b) with lower bound 0. Seven parameters. Gibbs
# sampler (every full conditional is normal or inverse gamma). No closed form; the
# reference integrates θ and μ out in closed form, y ~ N(m0 1, diag(s² + τ²) + s0² 1 1ᵀ),
# and τ² by quadrature on the log scale.

y <- c(-2.1, 3.4, 7.8, 1.2, 10.5)
s <- c(2, 2.5, 1.8, 3, 2.2)
J <- length(y)
hn <- list(y = y, s = s, m0 = 0, s0 = 5, a = 2, b = 10)
logpost_hn <- function(th, data) {
  theta <- th[paste0("theta", seq_along(data$y))]
  mu <- th[["mu"]]
  tau2 <- th[["tau2"]]
  sum(dnorm(data$y, theta, data$s, log = TRUE)) +
    sum(dnorm(theta, mu, sqrt(tau2), log = TRUE)) +
    dnorm(mu, data$m0, data$s0, log = TRUE) + dinvgamma_log(tau2, data$a, data$b)
}
gibbs_hn <- function(burnin, thin) {
  lapply(seq_len(nchains), function(j) {
    mu <- rnorm(1, mean(y), 3)
    tau2 <- 1 / rgamma(1, 2, 20)
    out <- matrix(NA_real_, ndraws, J + 2,
                  dimnames = list(NULL, c(paste0("theta", 1:J), "mu", "tau2")))
    for (it in seq_len(burnin + ndraws * thin)) {
      v <- 1 / (1 / s^2 + 1 / tau2)
      theta <- rnorm(J, v * (y / s^2 + mu / tau2), sqrt(v))
      vm <- 1 / (1 / hn$s0^2 + J / tau2)
      mu <- rnorm(1, vm * (hn$m0 / hn$s0^2 + sum(theta) / tau2), sqrt(vm))
      tau2 <- 1 / rgamma(1, hn$a + J / 2, hn$b + sum((theta - mu)^2) / 2)
      k <- it - burnin
      if (k > 0 && k %% thin == 0) out[k / thin, ] <- c(theta, mu, tau2)
    }
    out
  })
}
chains_hn <- gibbs_hn(burnin = 1000, thin = 5)
logmarg_hn <- function(u) {
  vapply(u, function(ui) {
    t2 <- exp(ui)
    dmvnorm_log(y, rep(hn$m0, J), diag(s^2 + t2) + hn$s0^2) +
      dinvgamma_log(t2, hn$a, hn$b) + ui
  }, 0)
}
umax <- optimize(logmarg_hn, c(-10, 10), maximum = TRUE)
shift <- umax$objective
# The integrand is below exp(-40) of its peak outside (-15, 25).
f <- function(u) exp(logmarg_hn(u) - shift)
stopifnot(f(-15) < exp(-40), f(25) < exp(-40))
I <- integrate(f, -15, umax$maximum, rel.tol = 1e-12, subdivisions = 1000L)$value +
  integrate(f, umax$maximum, 25, rel.tol = 1e-12, subdivisions = 1000L)$value
ref_hn <- shift + log(I)
run_model(5, "hierarchical", "hierarchical normal means, 5 groups, inverse-gamma variance",
          "Gibbs, 1000 burn-in, thinned by 5", chains_hn, logpost_hn, hn,
          list(y = fmt_array(y), s = fmt_array(s), m0 = fmt(hn$m0), s0 = fmt(hn$s0),
               a = fmt(hn$a), b = fmt(hn$b)),
          c(rep(-Inf, J + 1), 0), rep(Inf, J + 2),
          list(value = ref_hn, method = "quadrature over log tau2"))

# ---------------------------------------------------------------------------------------

header <- c(
  "# Reference values from R's bridgesampling package, written by",
  "# test/fixtures/generate_bridge.R. Regenerate with that script; do not edit by hand.",
  paste0("r_version = ", quote_str(R.version.string)),
  paste0("bridgesampling_version = ",
         quote_str(as.character(packageVersion("bridgesampling")))),
  paste0("date = ", quote_str(format(Sys.Date(), "%Y-%m-%d"))),
  paste0("seed = ", fmt_int(seed)),
  paste0("significant_digits = ", fmt_int(sig))
)
writeLines(c(header, lines), out_file)
