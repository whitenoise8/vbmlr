#' Wishart approximation of the precision matrix
#'
#' Approximates the variational distribution of the precision matrix
#' \eqn{\Omega = L'VL} by a Wishart distribution with the same mean, choosing the
#' degrees of freedom by expectation propagation (Proposition 3.5 and
#' Appendix C.1 of the paper).
#'
#' With constant volatility the approximation refers to \eqn{\Omega}. With
#' stochastic volatility it refers to \eqn{\Omega_{T+1}}, the precision one step
#' ahead: the log-variances are propagated with
#' \eqn{h_{j,T+1} = h_{j,T} + e_j}, \eqn{e_j \sim N(0, \psi_j)}, using the
#' posterior mean of \eqn{\psi_j} as a plug-in.
#'
#' @param mod a fit from \code{\link{VBmlr}}.
#' @return A list with \code{df}, the degrees of freedom, and \code{V}, the
#'   scale matrix of the Wishart approximation (so that \code{df * V} is the
#'   posterior mean of the precision matrix).
#' @export
qOmega <- function(mod) {
  d <- nrow(mod$Mu_q_theta)
  if (!isTRUE(mod$SV)) {
    Om <- mod$Omega_hat
    elogdet <- sum(digamma(mod$a_q_nu) - log(mod$b_q_nu))
  } else {
    nh <- ncol(mod$mu_q_h)
    mT <- mod$mu_q_h[, nh]; s2T <- mod$sigma2_q_h[, nh]
    Epsi <- mod$b_q_psi / (mod$a_q_psi - 1)
    Enu <- exp(-mT + 0.5 * (s2T + Epsi))
    IB <- diag(d) - mod$Mu_q_beta
    Om <- t(IB) %*% (Enu * IB)
    for (i in seq_len(d)) Om <- Om + Enu[i] * mod$Sigma_q_beta[, , i]
    elogdet <- -sum(mT)
  }
  Om <- (Om + t(Om)) / 2
  logdetOm <- as.numeric(determinant(Om, logarithm = TRUE)$modulus)
  f <- function(x) d * log(2) + logdetOm - d * log(x) + sum(digamma((x + 1 - seq_len(d)) / 2)) - elogdet
  df <- uniroot(f, interval = c(d - 1 + 1e-8, 100 * d + 1e4), extendInt = "upX", tol = 1e-10)$root
  V <- Om / df
  dimnames(V) <- list(rownames(mod$Mu_q_theta), rownames(mod$Mu_q_theta))
  list(df = df, V = V)
}

.check_z <- function(mod, z) {
  if (is.null(z)) z <- mod$data$z_next
  z <- as.numeric(z)
  if (length(z) != ncol(mod$Mu_q_theta))
    stop("'z' must have length ", ncol(mod$Mu_q_theta), " (lags of y, intercept, exogenous predictors)")
  z
}

#' Gaussian approximation of the variational predictive density
#'
#' Second-order (Gaussian) approximation of the one-step-ahead variational
#' predictive density (Appendix C.2 of the paper): the multivariate Student-t
#' implied by the Wishart approximation of \eqn{\Omega} is replaced by the closest
#' Gaussian in Kullback-Leibler divergence and integrated against
#' \eqn{q(\Theta)} in closed form.
#'
#' @param mod a fit from \code{\link{VBmlr}}.
#' @param qOm output of \code{\link{qOmega}(mod)}; computed if missing.
#' @param z regressor vector \eqn{z_T} (lags of y, then 1, then exogenous
#'   predictors, in the order of \code{colnames(mod$Mu_q_theta)}). Defaults to
#'   the last observation of the data used in the fit.
#' @return A list with \code{mu}, the predictive mean (\eqn{\hat\Theta z}), and
#'   \code{Sigma}, the predictive covariance
#'   \eqn{\frac{v}{v-2} S + \mathrm{diag}(z'\Sigma_{\theta_j} z)}.
#' @export
qApproxPredictive <- function(mod, qOm = qOmega(mod), z = NULL) {
  z <- .check_z(mod, z)
  d <- nrow(mod$Mu_q_theta)
  nu <- qOm$df - d + 1
  if (nu <= 2) stop("the Student-t predictive has no finite variance (degrees of freedom <= 2)")
  S <- solve(nu * qOm$V)                                  # scale of the Student-t
  par_var <- vapply(seq_len(d), function(j) drop(crossprod(z, mod$Sigma_q_theta[, , j] %*% z)), numeric(1))
  Sigma <- nu / (nu - 2) * S + diag(par_var, d)
  mu <- drop(mod$Mu_q_theta %*% z)
  names(mu) <- rownames(mod$Mu_q_theta)
  dimnames(Sigma) <- list(names(mu), names(mu))
  list(mu = mu, Sigma = Sigma)
}

#' Simulate from the variational predictive density
#'
#' Draws from the one-step-ahead variational predictive density
#' \eqn{\int t_v(y; \Theta z, S)\, q(\Theta)\, d\Theta} (equation (14) of the
#' paper), where the multivariate Student-t comes from the Wishart
#' approximation of the precision matrix (\code{\link{qOmega}}).
#'
#' @inheritParams qApproxPredictive
#' @param R number of draws.
#' @return A \code{d x R} matrix of draws.
#' @export
qExactPredictive <- function(mod, qOm = qOmega(mod), z = NULL, R = 5000) {
  z <- .check_z(mod, z)
  d <- nrow(mod$Mu_q_theta); k <- ncol(mod$Mu_q_theta)
  nu <- qOm$df - d + 1
  S <- solve(nu * qOm$V)
  # predictive means Theta^(r) z, row by row (rows of Theta are independent under q)
  means <- matrix(NA_real_, d, R)
  for (j in seq_len(d)) {
    L <- chol(mod$Sigma_q_theta[, , j])
    th <- matrix(rnorm(R * k), R, k) %*% L
    means[j, ] <- drop(mod$Mu_q_theta[j, ] %*% z) + drop(th %*% z)
  }
  # multivariate Student-t noise with scale S and nu degrees of freedom
  noise <- t(chol(S)) %*% matrix(rnorm(d * R), d, R)
  w <- sqrt(nu / rchisq(R, df = nu))
  out <- means + sweep(noise, 2, w, `*`)
  rownames(out) <- rownames(mod$Mu_q_theta)
  out
}

#' One-step-ahead predictive density
#'
#' @param object a fit from \code{\link{VBmlr}}.
#' @param z regressor vector for the forecast; defaults to the last observation
#'   of the data used in the fit (forecast of \eqn{y_{T+1}}).
#' @param type \code{"approx"} for the Gaussian approximation
#'   (\code{\link{qApproxPredictive}}) or \code{"exact"} for draws from the
#'   variational predictive (\code{\link{qExactPredictive}}).
#' @param R number of draws when \code{type = "exact"}.
#' @param ... unused.
#' @return A list with \code{mean} and \code{cov}; with \code{type = "exact"}
#'   also \code{draws} (\code{d x R}).
#' @export
predict.vbmlr <- function(object, z = NULL, type = c("approx", "exact"), R = 5000, ...) {
  type <- match.arg(type)
  qOm <- qOmega(object)
  if (type == "approx") {
    a <- qApproxPredictive(object, qOm, z)
    list(mean = a$mu, cov = a$Sigma)
  } else {
    dr <- qExactPredictive(object, qOm, z, R)
    list(mean = rowMeans(dr), cov = stats::cov(t(dr)), draws = dr)
  }
}
