#' vbmlr: Variational Inference for Large Bayesian Vector Autoregressions
#'
#' Mean-field variational Bayes (MFVB) for large vector autoregressions with
#' exogenous predictors, hierarchical shrinkage priors placed directly on the
#' reduced-form coefficients (normal, adaptive Bayesian lasso, adaptive
#' Normal-Gamma, horseshoe) and optional stochastic volatility, as proposed in
#' Bernardi, Bianchi and Bianco (2024).
#'
#' Main functions:
#' \itemize{
#'   \item \code{\link{VBmlr}}: fit the model;
#'   \item \code{\link{predict.vbmlr}}, \code{\link{qApproxPredictive}},
#'     \code{\link{qExactPredictive}}, \code{\link{qOmega}}: variational
#'     predictive density;
#'   \item \code{\link{SAVS}}: sparsify the posterior means;
#'   \item \code{\link{ran_mlr}}: simulate data;
#'   \item \code{\link{matrixplot}}, \code{\link{qDensity}}: plots.
#' }
#'
#' @references Bernardi, M., Bianchi, D. and Bianco, N. (2024). Variational
#'   inference for large Bayesian vector autoregressions. \emph{Journal of
#'   Business & Economic Statistics}, 42(3), 1066-1082.
#'   \doi{10.1080/07350015.2023.2290716}
#'
#' @useDynLib vbmlr, .registration = TRUE
#' @importFrom Rcpp sourceCpp
#' @importFrom stats rnorm rchisq qnorm dnorm qgamma dgamma uniroot optimize setNames
#' @importFrom utils modifyList
#' @keywords internal
"_PACKAGE"
