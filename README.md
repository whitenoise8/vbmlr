# vbmlr

<!-- badges: start -->
[![R-CMD-check](https://github.com/whitenoise8/vbmlr/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/whitenoise8/vbmlr/actions/workflows/R-CMD-check.yaml)
<!-- badges: end -->

Mean-field variational Bayes for large Bayesian vector autoregressions (VARs)
with exogenous predictors, hierarchical shrinkage priors and optional
stochastic volatility, as proposed in

> Bernardi, M., Bianchi, D. and Bianco, N. (2024). Variational Inference for
> Large Bayesian Vector Autoregressions. *Journal of Business & Economic
> Statistics*, 42(3), 1066–1082.
> [doi:10.1080/07350015.2023.2290716](https://doi.org/10.1080/07350015.2023.2290716)

The model is

$$y_t = \Theta z_{t-1} + u_t, \qquad u_t \sim N_d(0, \Omega_t^{-1}), \qquad z_{t-1} = (y_{t-1}', \dots, y_{t-L}', 1, x_{t-1}')'.$$

The shrinkage priors are placed directly on the reduced-form matrix $\Theta$,
not on a structural (Cholesky) representation. This means the prior structure
maps one-to-one into the posterior of $\Theta$, and point estimates are much
less sensitive to the ordering of the variables than with a structural
(Cholesky-based) prior. The precision matrix is factorised as
$\Omega_t = L' V_t L$, with $L$ unit lower-triangular and $V_t$ diagonal:
either constant or following log-volatility random walks.

Available priors on $\Theta$:

| `prior`    | Prior                                                     |
|------------|-----------------------------------------------------------|
| `"normal"` | $\theta_{jk} \sim N(0, \upsilon)$                         |
| `"lasso"`  | adaptive Bayesian lasso (Leng, Tran and Nott, 2014)       |
| `"ng"`     | adaptive Normal-Gamma (Griffin and Brown, 2010)           |
| `"hs"`     | horseshoe (Carvalho, Polson and Scott, 2010), one global scale per equation |

## Installation

The package contains C++ code, so a compiler toolchain is needed: [Rtools](https://cran.r-project.org/bin/windows/Rtools/)
on Windows, the Xcode command line tools on macOS (`xcode-select --install`).

```r
install.packages("remotes")
remotes::install_github("whitenoise8/vbmlr")
```

## Quick start

```r
library(vbmlr)

# Simulate a sparse VAR(1) with d = 10 variables and one exogenous predictor
set.seed(1)
d <- 10
Phi <- diag(0.4, d); Phi[cbind(2:d, 1:(d - 1))] <- 0.2
Gamma <- matrix(0, d, 1); Gamma[1, 1] <- 0.5
sim <- ran_mlr(361, list(Omega = diag(d), mu = rep(0, d), Phi = Phi, Gamma = Gamma))

# Fit: data are d x (T+1), variables in rows, time in columns
fit <- VBmlr(sim$Y, X = sim$X, prior = "hs", SV = TRUE)
fit                         # summary of the fit
coef(fit)                   # posterior means of Theta (lags, intercept, X)
coef(fit, sparse = TRUE)    # sparsified with SAVS (Ray and Bhattacharya, 2018)

# One-step-ahead variational predictive density
predict(fit)                          # Gaussian approximation: mean and covariance
predict(fit, type = "exact", R = 5000)$draws   # draws from the predictive

# Plots (need ggplot2)
matrixplot(Phi, coef(fit, sparse = TRUE)[, 1:d])   # true vs estimated
qDensity(fit, "theta", c(2, 1))                     # q(theta_21) with 95% HPD
```

A longer, self-checking example that installs the package from GitHub is in
[`examples/test_from_github.R`](examples/test_from_github.R).

## Data layout

* `Y` is a `d x (T+1)` matrix (one row per variable, time in columns, oldest
  first). The first `lags` columns are used only as regressors.
* `X` (optional) is a `p x (T+1)` matrix aligned in time with `Y`. Predictors
  enter with one lag: $x_{t-1}$ is used to predict $y_t$.
* `lags` sets the VAR order (default 1). `AR = FALSE` drops the lags of `Y`
  (multivariate predictive regression on `X` only).
* The shrinkage priors treat all coefficients on the same scale, so it is
  advisable to standardise the predictors (and `Y`) before fitting.

## Hyperparameters

Defaults are returned by `vbmlr_hyper()`. Pass any subset through `hyper`:

| Name           | Role                                                                 | Default |
|----------------|----------------------------------------------------------------------|---------|
| `a_nu`, `b_nu` | gamma prior on the precisions $\nu_j$ (constant volatility)          | 0.1, 0.1 |
| `a_om`, `b_om` | inverse-gamma prior on the log-volatility innovation variance $\psi_j$ | 1, 0.1 |
| `k0`           | $h_{j,0} \sim N(0, k_0 \psi_j)$                                       | 100 |
| `tau`          | prior variance of the Cholesky coefficients $\beta$                  | 1 |
| `ups`          | prior variance of $\theta_{jk}$ under the normal prior                | 1 |
| `h1`, `h2`     | gamma hyperprior of the lasso / Normal-Gamma scales $\lambda$        | 0.01, 0.01 |
| `h3`           | exponential hyperprior of the Normal-Gamma shape $\eta_j$            | 1 |

```r
fit <- VBmlr(sim$Y, prior = "ng", hyper = list(h1 = 0.1, h2 = 0.1))
```

## Output

`VBmlr()` returns an object of class `"vbmlr"` (a list). The main elements are:

* `Mu_q_theta`, `Sigma_q_theta`: variational means and covariances of the rows of $\Theta$;
* `Mu_q_beta`, `Sigma_q_beta`: the same for the Cholesky coefficients;
* `Omega_hat`: posterior mean of the precision matrix ($d \times d$, or $d \times d \times T$ with SV);
* `mu_q_h`, `sigma2_q_h`, `a_q_psi`, `b_q_psi`: stochastic-volatility quantities;
* `lowerBound`, `lowerBoundIter`: the evidence lower bound (ELBO);
* `convergence` (1 if the tolerances were met, 0 if `maxIter` was reached) and `iterations`.

The algorithm stops when the relative change of the ELBO is below `Tol_ELBO`
**and** the relative change of the variational means is below `Tol_Par`.

## Citation

```r
citation("vbmlr")
```

## Issues and contact

Please open an issue on GitHub, or write to *nicolas.bianco@kit.edu*.
