.prior_codes <- c(normal = 0L, lasso = 1L, ng = 2L, hs = 3L)

#' Default hyperparameters
#'
#' Returns the default hyperparameters used by \code{\link{VBmlr}}. Only the
#' entries relevant for the chosen prior and volatility specification are used.
#'
#' \describe{
#'   \item{\code{a_nu}, \code{b_nu}}{shape and rate of the gamma prior on the
#'     precisions \eqn{\nu_j} (constant volatility).}
#'   \item{\code{a_om}, \code{b_om}}{shape and scale of the inverse-gamma prior
#'     on the variance \eqn{\psi_j} of the log-volatility random walk
#'     (stochastic volatility).}
#'   \item{\code{k0}}{the initial log-volatility is \eqn{h_{j,0} \sim N(0, k_0 \psi_j)}.}
#'   \item{\code{tau}}{prior variance of the Cholesky coefficients \eqn{\beta}.}
#'   \item{\code{ups}}{prior variance of the coefficients under the normal prior.}
#'   \item{\code{h1}, \code{h2}}{shape and rate of the gamma hyperprior on the
#'     lasso \eqn{\lambda^2_{jk}} and Normal-Gamma \eqn{\lambda_{jk}} parameters.}
#'   \item{\code{h3}}{rate of the exponential hyperprior on the Normal-Gamma
#'     shape \eqn{\eta_j}.}
#' }
#' The horseshoe prior has no free hyperparameters.
#'
#' @return A named list.
#' @examples
#' vbmlr_hyper()
#' @export
vbmlr_hyper <- function() {
  list(a_nu = 0.1, b_nu = 0.1,
       a_om = 1, b_om = 0.1, k0 = 100,
       tau = 1, ups = 1,
       h1 = 0.01, h2 = 0.01, h3 = 1)
}

#' Variational Bayes for large Bayesian VARs
#'
#' Mean-field variational Bayes estimation of the vector autoregression with
#' exogenous predictors
#' \deqn{y_t = \Theta z_{t-1} + u_t, \qquad u_t \sim N_d(0, \Omega_t^{-1}),}
#' where \eqn{z_{t-1} = (y_{t-1}', \dots, y_{t-L}', 1, x_{t-1}')'}, with
#' hierarchical shrinkage priors on the reduced-form coefficients
#' \eqn{\Theta} and constant or stochastic volatility (Bernardi, Bianchi and
#' Bianco, 2024).
#'
#' @param Y numeric \code{d x (T+1)} matrix: one row per variable, one column per
#'   time point (oldest first). The first \code{lags} columns are used only as
#'   regressors.
#' @param X optional numeric \code{p x (T+1)} matrix of exogenous predictors,
#'   aligned in time with \code{Y}. Predictors enter with one lag:
#'   \eqn{x_{t-1}} is used to predict \eqn{y_t}. If \code{NULL}, only an
#'   intercept is included.
#' @param AR if \code{TRUE} (default), lagged values of \code{Y} are included.
#' @param lags number of lags of \code{Y} (VAR order) when \code{AR = TRUE}.
#' @param hyper list of hyperparameters; entries not supplied are taken from
#'   \code{\link{vbmlr_hyper}()}.
#' @param prior \code{"normal"} (Gaussian prior), \code{"lasso"} (adaptive
#'   Bayesian lasso), \code{"ng"} (adaptive Normal-Gamma) or \code{"hs"}
#'   (horseshoe, with one global scale per equation).
#' @param SV if \code{TRUE}, stochastic volatility is added to the model.
#' @param maxIter maximum number of iterations of the coordinate ascent algorithm.
#' @param Tol_ELBO tolerance on the relative change of the ELBO between two
#'   iterations.
#' @param Tol_Par tolerance on the relative change (Euclidean norm) of the
#'   variational means of \eqn{\Theta} and \eqn{B} between two iterations.
#'   The algorithm stops when both criteria are met.
#' @param Trace if \code{1}, print the progress of the algorithm.
#'
#' @return An object of class \code{"vbmlr"}, a list with elements
#' \item{Mu_q_theta}{\code{d x k} variational mean of \eqn{\Theta} (\code{k}
#'   regressors: lags of \code{Y}, intercept, \code{X}).}
#' \item{Sigma_q_theta}{\code{k x k x d} variational covariances of the rows of
#'   \eqn{\Theta}.}
#' \item{Mu_q_beta, Sigma_q_beta}{variational mean (\code{d x d}) and
#'   covariances (\code{d x d x d}) of the Cholesky coefficients.}
#' \item{Omega_hat}{posterior mean of the precision matrix: \code{d x d}, or
#'   \code{d x d x T} with stochastic volatility.}
#' \item{Sigma_hat}{(SV only) inverse of \code{Omega_hat} at each time point.}
#' \item{a_q_nu, b_q_nu}{(constant volatility) parameters of the gamma
#'   approximations of \eqn{\nu_j}.}
#' \item{mu_q_nu}{posterior mean of the precisions \eqn{\nu_j} (\code{d x T}
#'   with SV).}
#' \item{mu_q_h, sigma2_q_h}{(SV only) means and variances of the
#'   log-variances \eqn{h_{j,t}}, \code{d x (T+1)} (first column: \eqn{t = 0}).}
#' \item{a_q_psi, b_q_psi}{(SV only) parameters of the inverse-gamma
#'   approximation of the log-volatility innovation variances.}
#' \item{lowerBoundIter, lowerBound}{ELBO at each iteration and at the end.}
#' \item{iterations}{number of iterations performed.}
#' \item{convergence}{\code{1} if the tolerances were met, \code{0} if the
#'   algorithm stopped at \code{maxIter}.}
#' \item{data}{the response (\code{Y}) and regressor (\code{Z}) matrices used
#'   in the fit and the regressor vector \code{z_next} for a one-step-ahead
#'   forecast.}
#' plus the shrinkage moments of the chosen prior and the call settings.
#'
#' @references Bernardi, M., Bianchi, D. and Bianco, N. (2024). Variational
#'   inference for large Bayesian vector autoregressions. \emph{Journal of
#'   Business & Economic Statistics}, 42(3), 1066-1082.
#'   \doi{10.1080/07350015.2023.2290716}
#'
#' @examples
#' set.seed(1)
#' d <- 5
#' Phi <- diag(0.5, d); Phi[2, 1] <- 0.3
#' sim <- ran_mlr(201, list(Omega = diag(d), mu = rep(0, d), Phi = Phi))
#' fit <- VBmlr(sim$Y, prior = "hs")
#' fit
#' round(coef(fit), 2)
#' predict(fit)$mean
#' @export
VBmlr <- function(Y, X = NULL, AR = TRUE, lags = 1,
                  hyper = list(),
                  prior = c("normal", "lasso", "ng", "hs"),
                  SV = FALSE,
                  maxIter = 500,
                  Tol_ELBO = 1e-6,
                  Tol_Par = 1e-4,
                  Trace = 0) {
  cl <- match.call()
  prior <- match.arg(prior)

  # ---- data checks
  if (is.data.frame(Y)) Y <- as.matrix(Y)
  if (!is.matrix(Y) || !is.numeric(Y)) stop("'Y' must be a numeric matrix (variables in rows, time in columns)")
  if (anyNA(Y) || any(!is.finite(Y))) stop("'Y' contains missing or non-finite values")
  d <- nrow(Y); Tp1 <- ncol(Y)
  if (d < 2) stop("'Y' must have at least two rows (variables)")
  if (d > Tp1) warning("'Y' has more rows than columns: variables must be in rows and time in columns")
  if (!is.null(X)) {
    if (is.data.frame(X)) X <- as.matrix(X)
    if (is.vector(X)) X <- matrix(X, nrow = 1)
    if (!is.matrix(X) || !is.numeric(X)) stop("'X' must be a numeric matrix (predictors in rows, time in columns)")
    if (ncol(X) != Tp1) stop("'X' must have the same number of columns (time points) as 'Y'")
    if (anyNA(X) || any(!is.finite(X))) stop("'X' contains missing or non-finite values")
  }
  if (!is.logical(AR) || length(AR) != 1 || is.na(AR)) stop("'AR' must be TRUE or FALSE")
  if (!is.logical(SV) || length(SV) != 1 || is.na(SV)) stop("'SV' must be TRUE or FALSE")
  lags <- as.integer(lags)
  if (length(lags) != 1 || is.na(lags) || lags < 1) stop("'lags' must be a positive integer")
  if (!AR) lags <- 1L
  maxIter <- as.integer(maxIter)
  if (is.na(maxIter) || maxIter < 2) stop("'maxIter' must be at least 2")
  if (!is.numeric(Tol_ELBO) || Tol_ELBO < 0 || !is.numeric(Tol_Par) || Tol_Par < 0)
    stop("'Tol_ELBO' and 'Tol_Par' must be non-negative numbers")

  # ---- hyperparameters
  if (!is.list(hyper)) stop("'hyper' must be a list")
  defaults <- vbmlr_hyper()
  unknown <- setdiff(names(hyper), names(defaults))
  if (length(unknown)) warning("unknown hyperparameters ignored: ", paste(unknown, collapse = ", "))
  hyper <- modifyList(defaults, hyper[intersect(names(hyper), names(defaults))])
  bad <- names(hyper)[!vapply(hyper, function(v) is.numeric(v) && length(v) == 1 && is.finite(v) && v > 0, logical(1))]
  if (length(bad)) stop("hyperparameters must be positive numbers: ", paste(bad, collapse = ", "))

  # ---- names
  ynames <- if (!is.null(rownames(Y))) rownames(Y) else paste0("y", seq_len(d))
  xnames <- if (!is.null(X)) { if (!is.null(rownames(X))) rownames(X) else paste0("x", seq_len(nrow(X))) } else character(0)

  # ---- response and regressor matrices: column s of Zall predicts column s+1 of D
  cols <- lags:Tp1
  if (length(cols) < 3) stop("not enough time points for the requested number of lags")
  D <- Y[, cols, drop = FALSE]
  Zall <- rbind(matrix(1, 1, length(cols)), if (!is.null(X)) X[, cols, drop = FALSE] else NULL)
  rnames <- c("const", xnames)
  if (AR) {
    Ylags <- do.call(rbind, lapply(seq_len(lags), function(l) Y[, cols - l + 1, drop = FALSE]))
    Zall <- rbind(Ylags, Zall)
    rnames <- c(paste0(rep(ynames, lags), ".l", rep(seq_len(lags), each = d)), rnames)
  }
  Zall <- unname(as.matrix(Zall)); D <- unname(as.matrix(D))
  storage.mode(Zall) <- "double"; storage.mode(D) <- "double"

  out <- .vbmlr_fit(D, Zall, .prior_codes[[prior]], SV, hyper,
                    maxIter, Tol_ELBO, Tol_Par, as.integer(Trace))

  if (out$convergence == 0)
    warning("the algorithm did not converge in ", maxIter, " iterations; consider increasing 'maxIter'")

  # ---- names and bookkeeping
  out$lowerBoundIter <- as.vector(out$lowerBoundIter)
  dimnames(out$Mu_q_theta) <- list(ynames, rnames)
  dimnames(out$Sigma_q_theta) <- list(rnames, rnames, ynames)
  dimnames(out$Mu_q_beta) <- list(ynames, ynames)
  if (!SV) {
    dimnames(out$Omega_hat) <- list(ynames, ynames)
    out$a_q_nu <- setNames(as.vector(out$a_q_nu), ynames)
    out$b_q_nu <- setNames(as.vector(out$b_q_nu), ynames)
    out$mu_q_nu <- setNames(as.vector(out$mu_q_nu), ynames)
  } else {
    out$a_q_psi <- setNames(as.vector(out$a_q_psi), ynames)
    out$b_q_psi <- setNames(as.vector(out$b_q_psi), ynames)
    rownames(out$mu_q_h) <- rownames(out$sigma2_q_h) <- rownames(out$mu_q_nu) <- ynames
  }
  n <- ncol(D) - 1
  out$data <- list(Y = D[, -1, drop = FALSE], Z = Zall[, -(n + 1), drop = FALSE],
                   z_next = Zall[, n + 1])
  names(out$data$z_next) <- rnames
  out$Znorm2 <- rowSums(out$data$Z^2)
  out$prior <- prior
  out$SV <- SV
  out$AR <- AR
  out$lags <- lags
  out$hyper <- hyper
  out$dims <- c(d = d, k = length(rnames), T = n)
  out$call <- cl
  class(out) <- c("vbmlr", "list")
  out
}

#' @export
print.vbmlr <- function(x, ...) {
  cat("Variational Bayes VAR (vbmlr)\n")
  cat("  prior:      ", switch(x$prior, normal = "normal", lasso = "adaptive Bayesian lasso",
                                ng = "adaptive Normal-Gamma", hs = "horseshoe"), "\n", sep = "")
  cat("  volatility: ", if (x$SV) "stochastic" else "constant", "\n", sep = "")
  cat("  dimensions: d = ", x$dims[["d"]], " equations, k = ", x$dims[["k"]],
      " regressors, T = ", x$dims[["T"]], " observations",
      if (x$AR) paste0(", ", x$lags, " lag(s)") else "", "\n", sep = "")
  cat("  iterations: ", x$iterations, if (x$convergence == 1) " (converged)" else " (NOT converged)", "\n", sep = "")
  cat("  ELBO:       ", format(x$lowerBound, digits = 8), "\n", sep = "")
  invisible(x)
}

#' Coefficients of a fitted model
#'
#' @param object a \code{"vbmlr"} fit.
#' @param sparse if \code{TRUE}, the posterior means are sparsified with
#'   \code{\link{SAVS}}.
#' @param ... unused.
#' @return The \code{d x k} matrix of posterior means of \eqn{\Theta}.
#' @export
coef.vbmlr <- function(object, sparse = FALSE, ...) {
  if (sparse) SAVS(object) else object$Mu_q_theta
}

#' @export
fitted.vbmlr <- function(object, ...) {
  object$Mu_q_theta %*% object$data$Z
}

#' @export
residuals.vbmlr <- function(object, ...) {
  object$data$Y - fitted.vbmlr(object)
}
