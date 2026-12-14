// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

using namespace arma;

// Simulate from y_t = mu + Phi y_{t-1} + Gamma x_{t-1} + u_t, u_t ~ N(0, Omega^{-1}),
// x_t ~ N(0, I). Uses R's random number generator (set the seed in R).
// [[Rcpp::export(name = ".ran_mlr_cpp")]]
Rcpp::List ran_mlr_cpp(int n, const arma::mat& Omega, const arma::vec& mu,
                       const arma::mat& Phi, const arma::mat& Gamma, int nburn) {
  const uword d = Omega.n_cols, p = Gamma.n_cols;
  const mat Sigma = inv_sympd(Omega);
  mat Y(d, n + nburn, fill::zeros), X(p, n + nburn, fill::zeros);
  Y.col(0) = mvnrnd(mu, Sigma, 1);
  X.col(0) = randn<vec>(p);
  for (int t = 1; t < n + nburn; t++) {
    X.col(t) = randn<vec>(p);
    Y.col(t) = mvnrnd(mu + Phi * Y.col(t - 1) + Gamma * X.col(t - 1), Sigma, 1);
  }
  return Rcpp::List::create(Rcpp::Named("Y") = Y.cols(nburn, n + nburn - 1),
                            Rcpp::Named("X") = X.cols(nburn, n + nburn - 1));
}
