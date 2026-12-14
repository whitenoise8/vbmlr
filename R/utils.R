#' Signal adaptive variable selector (SAVS)
#'
#' Sparsifies posterior means with the SAVS rule of Ray and Bhattacharya
#' (2018): coefficient \eqn{\hat\theta_{jk}} is set to zero when
#' \eqn{|\hat\theta_{jk}|\, \|z_k\|^2 \le |\hat\theta_{jk}|^{-2}}, where
#' \eqn{z_k} is the \eqn{k}-th regressor over the estimation sample.
#'
#' @param Par_hat either a fit from \code{\link{VBmlr}} (the regressors stored
#'   in the fit are used and \code{Z} is ignored) or a \code{d x k} matrix of
#'   posterior means.
#' @param Z when \code{Par_hat} is a matrix: the \code{k x T} matrix of
#'   regressors, one row per column of \code{Par_hat}.
#' @return The sparsified \code{d x k} coefficient matrix.
#' @references Ray, P. and Bhattacharya, A. (2018). Signal adaptive variable
#'   selector for the horseshoe prior. arXiv:1810.09004.
#' @export
SAVS <- function(Par_hat, Z = NULL) {
  if (inherits(Par_hat, "vbmlr")) {
    znorm2 <- Par_hat$Znorm2
    Par_hat <- Par_hat$Mu_q_theta
  } else {
    Par_hat <- as.matrix(Par_hat)
    if (is.null(Z)) stop("'Z' is required when 'Par_hat' is a matrix")
    Z <- as.matrix(Z)
    if (nrow(Z) != ncol(Par_hat)) stop("'Z' must have one row per column of 'Par_hat'")
    znorm2 <- rowSums(Z^2)
  }
  keep <- sweep(abs(Par_hat), 2, znorm2, `*`) > 1 / Par_hat^2
  Par_hat * keep
}

#' Simulate from a VAR(1) with exogenous predictors
#'
#' Generates \eqn{y_t = \mu + \Phi y_{t-1} + \Gamma x_{t-1} + u_t},
#' \eqn{u_t \sim N_d(0, \Omega^{-1})}, with \eqn{x_t \sim N_p(0, I)}.
#'
#' @param n number of time points returned.
#' @param params list with \code{Omega} (\code{d x d} precision matrix),
#'   \code{mu} (intercept, length \code{d}), \code{Phi} (\code{d x d}
#'   autoregressive matrix) and, optionally, \code{Gamma} (\code{d x p}
#'   coefficients of the exogenous predictors; default: one predictor with zero
#'   coefficients).
#' @param nburn number of initial observations discarded.
#' @param seed_set if positive, the seed passed to \code{set.seed()}.
#' @return A list with \code{Y} (\code{d x n}) and \code{X} (\code{p x n}).
#' @examples
#' sim <- ran_mlr(100, list(Omega = diag(3), mu = rep(0, 3), Phi = diag(0.5, 3)), seed_set = 1)
#' dim(sim$Y)
#' @export
ran_mlr <- function(n, params, nburn = 1000, seed_set = 0) {
  if (!all(c("Omega", "mu", "Phi") %in% names(params)))
    stop("'params' must contain 'Omega', 'mu' and 'Phi'")
  Omega <- as.matrix(params$Omega); d <- ncol(Omega)
  Phi <- as.matrix(params$Phi)
  if (any(dim(Phi) != d)) stop("'Phi' must be d x d")
  Gamma <- if (is.null(params$Gamma)) matrix(0, d, 1) else as.matrix(params$Gamma)
  if (nrow(Gamma) != d) stop("'Gamma' must have d rows")
  mu <- as.numeric(params$mu)
  if (length(mu) != d) stop("'mu' must have length d")
  if (max(Mod(eigen(Phi, only.values = TRUE)$values)) >= 1) warning("'Phi' is not stationary")
  if (seed_set > 0) set.seed(seed_set)
  .ran_mlr_cpp(as.integer(n), Omega, mu, Phi, Gamma, as.integer(nburn))
}

.need_ggplot <- function() {
  if (!requireNamespace("ggplot2", quietly = TRUE))
    stop("this function requires the 'ggplot2' package: install.packages(\"ggplot2\")")
}

#' Heatmap of a coefficient matrix
#'
#' @param m1 matrix to plot.
#' @param m2 optional second matrix with the same number of rows, plotted to
#'   the right of \code{m1} on the same colour scale (e.g. estimated vs true, or
#'   autoregressive vs exogenous coefficients).
#' @return The \code{ggplot} object, invisibly (the plot is printed).
#' @examples
#' if (requireNamespace("ggplot2", quietly = TRUE)) matrixplot(diag(3))
#' @export
matrixplot <- function(m1, m2 = NULL) {
  .need_ggplot()
  m1 <- as.matrix(m1)
  d <- nrow(m1); p1 <- ncol(m1)
  long <- function(m, offset) {
    data.frame(x = rep(seq_len(ncol(m)), each = nrow(m)) + offset,
               y = rep(rev(seq_len(nrow(m))), times = ncol(m)),
               value = as.vector(m))
  }
  df <- long(m1, 0)
  xlab <- if (!is.null(colnames(m1))) colnames(m1) else as.character(seq_len(p1))
  xbreaks <- seq_len(p1)
  rects <- data.frame(xmin = 0.5, xmax = p1 + 0.5)
  if (!is.null(m2)) {
    m2 <- as.matrix(m2)
    if (nrow(m2) != d) stop("'m1' and 'm2' must have the same number of rows")
    p2 <- ncol(m2)
    df <- rbind(df, long(m2, p1 + 1))
    xlab <- c(xlab, if (!is.null(colnames(m2))) colnames(m2) else as.character(seq_len(p2)))
    xbreaks <- c(xbreaks, p1 + 1 + seq_len(p2))
    rects <- rbind(rects, data.frame(xmin = p1 + 1.5, xmax = p1 + p2 + 1.5))
  }
  ylab <- if (!is.null(rownames(m1))) rev(rownames(m1)) else as.character(rev(seq_len(d)))
  lim <- max(abs(df$value), 1e-12)
  x <- y <- value <- xmin <- xmax <- NULL
  pl <- ggplot2::ggplot(df, ggplot2::aes(x = x, y = y, fill = value)) +
    ggplot2::geom_tile() +
    ggplot2::scale_fill_gradient2(low = "red", mid = "white", high = "blue", midpoint = 0,
                                  limits = c(-lim, lim), name = "Value") +
    ggplot2::geom_rect(data = rects, ggplot2::aes(xmin = xmin, xmax = xmax, ymin = 0.5, ymax = d + 0.5),
                       inherit.aes = FALSE, colour = "black", fill = NA, linetype = "dashed") +
    ggplot2::scale_x_continuous(breaks = xbreaks, labels = xlab, expand = c(0, 0)) +
    ggplot2::scale_y_continuous(breaks = seq_len(d), labels = ylab, expand = c(0, 0)) +
    ggplot2::theme_minimal(base_size = 13) +
    ggplot2::theme(panel.grid = ggplot2::element_blank(), axis.title = ggplot2::element_blank(),
                   axis.text.x = ggplot2::element_text(angle = 90, vjust = 0.4))
  print(pl)
  invisible(pl)
}

.hpd_gamma <- function(shape, rate, level) {
  w <- function(p) qgamma(p + level, shape, rate) - qgamma(p, shape, rate)
  p <- optimize(w, c(0, 1 - level))$minimum
  qgamma(c(p, p + level), shape, rate)
}

#' Plot an optimal variational density
#'
#' Plots the variational density of one entry of \eqn{\Theta} (\code{"theta"}),
#' of the Cholesky factor \eqn{B} (\code{"beta"}) or, for constant volatility, of
#' a precision \eqn{\nu_j} (\code{"nu"}), with its highest posterior density
#' interval.
#'
#' @param mod a fit from \code{\link{VBmlr}}.
#' @param param \code{"theta"}, \code{"beta"} or \code{"nu"}.
#' @param index \code{c(j, k)}: row and column of the entry (for \code{"nu"},
#'   \code{j} alone is enough).
#' @param level probability of the HPD interval.
#' @return The \code{ggplot} object; the HPD interval is attached as attribute
#'   \code{"hpd"} and printed.
#' @export
qDensity <- function(mod, param = c("theta", "beta", "nu"), index, level = 0.95) {
  .need_ggplot()
  param <- match.arg(param)
  d <- nrow(mod$Mu_q_theta); k <- ncol(mod$Mu_q_theta)
  j <- as.integer(index[1]); kk <- if (length(index) > 1) as.integer(index[2]) else j
  if (param == "theta") {
    if (j < 1 || j > d || kk < 1 || kk > k) stop("'index' must be within 1..", d, " x 1..", k)
    m <- mod$Mu_q_theta[j, kk]; s <- sqrt(mod$Sigma_q_theta[kk, kk, j])
    lab <- bquote(theta[.(paste0(j, ",", kk))])
  } else if (param == "beta") {
    if (j < 2 || j > d || kk < 1 || kk >= j) stop("for 'beta', 'index' must satisfy 1 <= k < j <= ", d)
    m <- mod$Mu_q_beta[j, kk]; s <- sqrt(mod$Sigma_q_beta[kk, kk, j])
    lab <- bquote(beta[.(paste0(j, ",", kk))])
  } else {
    if (isTRUE(mod$SV)) stop("'nu' is time-varying with stochastic volatility; see mod$mu_q_nu")
    if (j < 1 || j > d) stop("'index' must be within 1..", d)
    a <- mod$a_q_nu[j]; b <- mod$b_q_nu[j]
    m <- a / b; s <- sqrt(a) / b
    lab <- bquote(nu[.(j)])
  }
  if (param == "nu") {
    hpd <- .hpd_gamma(a, b, level)
    dens <- function(x) dgamma(x, a, b)
    xr <- c(max(0, m - 4 * s), m + 4 * s)
  } else {
    hpd <- m + c(-1, 1) * qnorm(0.5 + level / 2) * s
    dens <- function(x) dnorm(x, m, s)
    xr <- m + c(-4, 4) * s
  }
  fh <- dens(hpd[1])
  seg <- data.frame(x = hpd, y0 = 0, y1 = fh)
  x <- y0 <- y1 <- NULL
  p <- ggplot2::ggplot() +
    ggplot2::stat_function(fun = dens, xlim = xr, linewidth = 1.1) +
    ggplot2::geom_segment(data = seg, ggplot2::aes(x = x, xend = x, y = y0, yend = y1),
                          colour = "red", alpha = 0.6, linewidth = 1.1) +
    ggplot2::labs(x = lab, y = NULL,
                  title = sprintf("mean = %.3f, sd = %.3f, %g%% HPD = [%.4f, %.4f]", m, s, 100 * level, hpd[1], hpd[2])) +
    ggplot2::theme_minimal(base_size = 13) +
    ggplot2::theme(plot.title = ggplot2::element_text(hjust = 0.5))
  message(sprintf("%g%% HPD interval: [%.4f ; %.4f]", 100 * level, hpd[1], hpd[2]))
  attr(p, "hpd") <- hpd
  p
}
