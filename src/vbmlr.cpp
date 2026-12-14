// Mean-field variational Bayes for large Bayesian VARs with exogenous
// predictors, hierarchical shrinkage priors and (optionally) stochastic
// volatility. Bernardi, Bianchi and Bianco (2024), Journal of Business &
// Economic Statistics 42(3), 1066-1082.
//
// One routine covers the four priors (normal, adaptive lasso, adaptive
// Normal-Gamma, horseshoe) with constant or stochastic volatility.
// Equation and proposition numbers refer to the paper and its supplement.

// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include "vbmlr_utils.h"

using namespace arma;
using namespace vbmlr;

enum PriorType { PRIOR_NORMAL = 0, PRIOR_LASSO = 1, PRIOR_NG = 2, PRIOR_HS = 3 };

static double hyper_get(const Rcpp::List& h, const char* name) {
  if (!h.containsElementNamed(name)) Rcpp::stop("hyperparameter '%s' is missing", name);
  return Rcpp::as<double>(h[name]);
}

// [[Rcpp::export(name = ".vbmlr_fit")]]
Rcpp::List vbmlr_fit(const arma::mat& D, const arma::mat& X, int prior, bool sv,
                     Rcpp::List hyper, int maxIter = 500, double tolELBO = 1e-6,
                     double tolPar = 1e-4, int trace = 0) {

  // ------------------------------------------------------------------ dims
  const uword d = D.n_rows, n = D.n_cols - 1, dz = X.n_rows;
  const double dd = (double) d, nn = (double) n, Dz = (double) dz;
  if (X.n_cols != D.n_cols) Rcpp::stop("Y and the regressors must have the same number of columns");
  if (n < 2) Rcpp::stop("at least three time points are needed");

  // ------------------------------------------------------- hyperparameters
  const double tau = hyper_get(hyper, "tau");
  double ups = 1.0, a_nu = 0.0, b_nu = 0.0, a_om = 0.0, b_om = 0.0, k0 = 100.0;
  double h1 = 0.0, h2 = 0.0, h3 = 0.0;
  if (prior == PRIOR_NORMAL) ups = hyper_get(hyper, "ups");
  if (prior == PRIOR_LASSO || prior == PRIOR_NG) { h1 = hyper_get(hyper, "h1"); h2 = hyper_get(hyper, "h2"); }
  if (prior == PRIOR_NG) h3 = hyper_get(hyper, "h3");
  if (sv) {
    a_om = hyper_get(hyper, "a_om"); b_om = hyper_get(hyper, "b_om");
    if (hyper.containsElementNamed("k0")) k0 = hyper_get(hyper, "k0");
  } else {
    a_nu = hyper_get(hyper, "a_nu"); b_nu = hyper_get(hyper, "b_nu");
  }

#ifdef VBMLR_LEGACY
  const double sv_tol = 1e-3;
#else
  const double sv_tol = 1e-6;
#endif
  const int sv_maxit = 500;

  // ------------------------------------------------------------------ data
  const mat Y = D.cols(1, n);          // y_1, ..., y_T            (d  x n)
  const mat Z = X.cols(0, n - 1);      // z_0, ..., z_{T-1}        (dz x n)
  const mat ZZ = Z * Z.t();
  const mat ZY = Z * Y.t();            // dz x d
  const mat Id = eye(d, d);

  // ---------------------------------------------------------- q(Theta), q(B)
  mat M(d, dz, fill::zeros);                       // E[Theta]
  cube S(dz, dz, d);                               // Var[theta_j]
  for (uword j = 0; j < d; j++) S.slice(j) = eye(dz, dz);
  vec logdetS(d, fill::zeros);
  mat Mb(d, d, fill::zeros);                       // E[B]
  cube Sb(d, d, d, fill::zeros);                   // Var[beta_j] (top-left j x j)
  vec logdetSb(d, fill::zeros);

  // ------------------------------------------------------------ volatility
  vec a_q_nu(d), b_q_nu(d, fill::ones), Enu(d, fill::ones), Elognu(d, fill::zeros);
  a_q_nu.fill(nn / 2.0 + a_nu);
  mat Enu_t(d, n, fill::ones);                     // E[nu_{j,t}]       (SV)
  mat mu_h(d, n + 1, fill::ones), s2_h(d, n + 1, fill::ones);
  vec logdetP_h(d, fill::zeros), EhQh(d, fill::zeros);
  vec A_psi(d), B_psi(d, fill::ones), Einv_psi(d);
  A_psi.fill(a_om + 0.5 * (nn + 1.0));
  Einv_psi.fill(3.0);
  vec qdiag(n + 1);                                // diagonal of Q (random walk precision)
  qdiag.fill(2.0); qdiag(0) = 1.0 + 1.0 / k0; qdiag(n) = 1.0;
  mat Omega(d, d, fill::eye);
  cube Omega_t;
  if (sv) Omega_t.set_size(d, d, n);

  // ---------------------------------------------------------------- priors
  mat Eups(d, dz), Einv_ups(d, dz), Elog_ups(d, dz), Hups(d, dz, fill::zeros);
  mat Elam(d, dz, fill::ones), Elog_lam(d, dz, fill::zeros), a_lam(d, dz, fill::ones), b_lam(d, dz, fill::ones);
  vec Eeta(d), logC_eta(d, fill::zeros);
  mat b_ups2(d, dz, fill::ones), Einv_ups2(d, dz, fill::ones), b_lamhs(d, dz, fill::ones), Einv_lamhs(d, dz, fill::ones);
  vec A_gam(d), B_gam(d, fill::ones), Einv_gam(d, fill::ones), b_xi(d, fill::ones), Einv_xi(d, fill::ones);
  if (prior == PRIOR_LASSO) {
    Eups.ones(); Einv_ups.ones(); Elog_ups.zeros();
  }
  if (prior == PRIOR_NG) {
    Eups.fill(0.1); Einv_ups.fill(0.1); Elog_ups.fill(std::log(0.1));
    Elog_lam.ones(); Eeta.fill(0.8);
  }
#ifdef VBMLR_LEGACY
  A_gam.fill(0.5 * (dd + 1.0));
#else
  A_gam.fill(0.5 * (Dz + 1.0));
#endif

  auto prior_precision = [&](uword j) -> rowvec {
    switch (prior) {
    case PRIOR_LASSO: case PRIOR_NG: return Einv_ups.row(j);
    case PRIOR_HS: return Einv_gam(j) * Einv_ups2.row(j);
    default: return rowvec(dz, fill::value(1.0 / ups));
    }
  };

  // Update of the shrinkage parameters of row j, given q(theta_j)
  auto update_prior_row = [&](uword j) {
    vec m2 = S.slice(j).diag() + square(M.row(j).t());   // E[theta_jk^2]
    if (prior == PRIOR_LASSO) {                         // Propositions B.2.2-B.2.3
      for (uword k = 0; k < dz; k++) {
        GIGmoments g = gig_moments(0.5, Elam(j, k), m2(k));
        Eups(j, k) = g.Ex; Einv_ups(j, k) = g.Einv; Elog_ups(j, k) = g.Elog; Hups(j, k) = g.entropy;
        a_lam(j, k) = 1.0 + h1; b_lam(j, k) = 0.5 * Eups(j, k) + h2;
        Elam(j, k) = a_lam(j, k) / b_lam(j, k);
        Elog_lam(j, k) = ga_elog(a_lam(j, k), b_lam(j, k));
      }
    } else if (prior == PRIOR_NG) {                     // Propositions B.3.1-B.3.3
      double eta = Eeta(j);
      for (uword k = 0; k < dz; k++) {
        double a = std::max(eta * Elam(j, k), 1e-12);
        bool with_dlog = true;
#ifdef VBMLR_LEGACY
        a += 1e-4;
        with_dlog = !sv;
#endif
        GIGmoments g = gig_moments(eta - 0.5, a, m2(k), with_dlog);
        Eups(j, k) = g.Ex; Einv_ups(j, k) = g.Einv; Elog_ups(j, k) = g.Elog; Hups(j, k) = g.entropy;
        a_lam(j, k) = eta + h1; b_lam(j, k) = 0.5 * eta * Eups(j, k) + h2;
        Elam(j, k) = a_lam(j, k) / b_lam(j, k);
        Elog_lam(j, k) = ga_elog(a_lam(j, k), b_lam(j, k));
      }
      double c = 0.5 * accu(Eups.row(j) % Elam.row(j)) + h3 - accu(Elog_ups.row(j)) -
        accu(Elog_lam.row(j)) + Dz * M_LN2;
#ifdef VBMLR_LEGACY
      EtaMoments em = eta_moments_legacy(Dz, c);
#else
      EtaMoments em = eta_moments(Dz, c);
#endif
      Eeta(j) = em.mean; logC_eta(j) = em.logC;
    } else if (prior == PRIOR_HS) {                     // Propositions B.4.2-B.4.5 (row-wise global scale)
      b_ups2.row(j) = 0.5 * m2.t() * Einv_gam(j) + Einv_lamhs.row(j);
      Einv_ups2.row(j) = 1.0 / b_ups2.row(j);
      b_lamhs.row(j) = 1.0 + Einv_ups2.row(j);
      Einv_lamhs.row(j) = 1.0 / b_lamhs.row(j);
      B_gam(j) = 0.5 * accu(m2.t() % Einv_ups2.row(j)) + Einv_xi(j);
      Einv_gam(j) = A_gam(j) / B_gam(j);
      b_xi(j) = 1.0 + Einv_gam(j);
      Einv_xi(j) = 1.0 / b_xi(j);
    }
  };

  // ------------------------------------------------------------- iterate
  vec elboIter(maxIter, fill::zeros);
  vec oldPar = join_vert(vectorise(M), vectorise(Mb));
  double elboOld = 0.0, dElbo = NA_REAL, dPar = NA_REAL;
  bool converged = false;
  int it = 0;

  while (it < maxIter) {
    it++;
    Rcpp::checkUserInterrupt();

    // E[z_t' Sigma_theta_i z_t]: summed over t (constant volatility) or per t (SV)
    vec trSZZ(d);
    mat G;
    if (!sv) {
      for (uword i = 0; i < d; i++) trSZZ(i) = accu(S.slice(i) % ZZ);
    } else {
      G.set_size(d, n);
      for (uword i = 0; i < d; i++) G.row(i) = sum((S.slice(i) * Z) % Z, 0);
    }

    // ----- equation-by-equation block: beta_j and nu_j (or h_j, psi_j)
    for (uword j = 0; j < d; j++) {
      rowvec ej = Y.row(j) - M.row(j) * Z;          // y_j - theta_j z
      double W = 0.0;                              // sum_t E[eps_jt^2]   (constant vol.)
      rowvec Eeps2;                                // E[eps_jt^2]          (SV)
      if (j == 0) {
        if (!sv) W = accu(square(ej)) + trSZZ(0);
        else Eeps2 = square(ej) + G.row(0);
      } else {
        mat Q = Y.rows(0, j - 1) - M.rows(0, j - 1) * Z;     // r_{j,t}
        mat Sbj; vec mbj;
        if (!sv) {                                              // Proposition B.1.4
          vec kv = trSZZ.subvec(0, j - 1);
          mat QQ = Q * Q.t();
          Sbj = inv_sympd(Enu(j) * (QQ + diagmat(kv)) + eye(j, j) / tau);
          mbj = Sbj * (Enu(j) * (Q * ej.t()));
          rowvec res = ej - mbj.t() * Q;
          W = accu(square(res)) + trSZZ(j) + accu(square(mbj) % kv) + accu(Sbj % QQ) + accu(Sbj.diag() % kv);
        } else {
          rowvec w = Enu_t.row(j);
          vec kv = G.rows(0, j - 1) * w.t();
          mat Qw = Q.each_row() % w;
          Sbj = inv_sympd(Qw * Q.t() + diagmat(kv) + eye(j, j) / tau);
          mbj = Sbj * (Qw * ej.t());
          rowvec res = ej - mbj.t() * Q;
          Eeps2 = square(res) + G.row(j) + square(mbj).t() * G.rows(0, j - 1) +
            sum((Sbj * Q) % Q, 0) + Sbj.diag().t() * G.rows(0, j - 1);
        }
        Mb(j, span(0, j - 1)) = mbj.t();
        Sb.slice(j).submat(0, 0, j - 1, j - 1) = Sbj;
        logdetSb(j) = log_det_sympd(Sbj);
      }

      if (!sv) {                                                // Proposition B.1.3
        b_q_nu(j) = b_nu + 0.5 * W;
        Enu(j) = a_q_nu(j) / b_q_nu(j);
        Elognu(j) = ga_elog(a_q_nu(j), b_q_nu(j));
      } else {                                                  // Propositions B.1.1, B.1.7
        vec mu = mu_h.row(j).t(), s2 = s2_h.row(j).t();
        vec splus(n + 1, fill::zeros); splus.subvec(1, n) = Eeps2.t();
        vec ind(n + 1, fill::ones); ind(0) = 0.0;
        double mpsi = Einv_psi(j);
        TriResult tri;
        for (int k = 0; k < sv_maxit; k++) {
          vec dvec = splus % exp(-mu + 0.5 * s2);
          vec Qmu = qdiag % mu;
          Qmu.subvec(0, n - 1) -= mu.subvec(1, n);
          Qmu.subvec(1, n) -= mu.subvec(0, n - 1);
          vec grad = -0.5 * ind + 0.5 * dvec - mpsi * Qmu;
          tri = tridiag_solve(0.5 * dvec + mpsi * qdiag, -mpsi, grad);
          s2 = tri.diag_inv;
          double delta = max(abs(tri.x));
          mu += tri.x;
          if (delta < sv_tol) break;
        }
        mu_h.row(j) = mu.t(); s2_h.row(j) = s2.t();
        logdetP_h(j) = tri.logdet;
        Enu_t.row(j) = exp(-mu.subvec(1, n) + 0.5 * s2.subvec(1, n)).t();
        // E[h' Q h] = mu' Q mu + tr(Sigma_h Q)
        vec Qmu = qdiag % mu;
        Qmu.subvec(0, n - 1) -= mu.subvec(1, n);
        Qmu.subvec(1, n) -= mu.subvec(0, n - 1);
        EhQh(j) = dot(mu, Qmu) + dot(qdiag, s2) - 2.0 * accu(tri.offdiag_inv);
#ifdef VBMLR_LEGACY
        double ehqh_update = EhQh(j) - (1.0 / k0) * (mu(0) * mu(0) + s2(0));
#else
        double ehqh_update = EhQh(j);
#endif
        B_psi(j) = b_om + 0.5 * ehqh_update;
        Einv_psi(j) = A_psi(j) / B_psi(j);
      }
    }

    // ----- E[Omega] = E[(I - B)' V (I - B)] (Proposition B.1.5)
    if (!sv) {
      mat C(d, d, fill::zeros);
      for (uword i = 0; i < d; i++) C += Enu(i) * Sb.slice(i);
      Omega = (Id - Mb).t() * diagmat(Enu) * (Id - Mb) + C;
    } else {
      mat Sbmat(Sb.memptr(), d * d, d, false, true);
      mat Cmat = Sbmat * Enu_t;                    // column t holds vec(C_t)
      mat IB = Id - Mb;
      for (uword t = 0; t < n; t++) {
        mat Ct(Cmat.colptr(t), d, d, false, true);
        Omega_t.slice(t) = IB.t() * diagmat(Enu_t.col(t)) * IB + Ct;
      }
    }

    // ----- rows of Theta (Propositions 3.1-3.4)
    if (!sv) {
      mat ZYO = ZY * Omega;                        // column j: sum_k omega_jk Z y_k'
      for (uword j = 0; j < d; j++) {
        mat P = Omega(j, j) * ZZ + diagmat(prior_precision(j));
        S.slice(j) = inv_sympd(P);
        logdetS(j) = -log_det_sympd(P);
        vec v = M.t() * Omega.col(j) - M.row(j).t() * Omega(j, j);   // sum_{k != j} omega_jk theta_k
        M.row(j) = (S.slice(j) * (ZYO.col(j) - ZZ * v)).t();
        update_prior_row(j);
      }
    } else {
      for (uword j = 0; j < d; j++) {
        mat F = M * Z;
        rowvec wjj(n), wy(n), wt(n);
        for (uword t = 0; t < n; t++) {
          const double* om = Omega_t.slice(t).colptr(j);           // symmetric: column j = row j
          double sy = 0.0, sf = 0.0;
          for (uword k = 0; k < d; k++) { sy += om[k] * Y(k, t); sf += om[k] * F(k, t); }
          wjj(t) = om[j];
          wy(t) = sy;
          wt(t) = sf - om[j] * F(j, t);
        }
        mat Zw = Z.each_row() % wjj;
        mat P = Zw * Z.t() + diagmat(prior_precision(j));
        S.slice(j) = inv_sympd(P);
        logdetS(j) = -log_det_sympd(P);
        M.row(j) = (S.slice(j) * (Z * (wy - wt).t())).t();
        update_prior_row(j);
      }
    }

    // ----- evidence lower bound
    double elbo = 0.0;
    mat E = Y - M * Z;
    if (!sv) {
      vec trS(d);
      for (uword i = 0; i < d; i++) trS(i) = accu(S.slice(i) % ZZ);
      elbo += -0.5 * nn * dd * LOG2PI + 0.5 * nn * accu(Elognu) -
        0.5 * (accu((Omega * E) % E) + accu(Omega.diag() % trS));
      for (uword j = 0; j < d; j++)
        elbo += a_nu * std::log(b_nu) - R::lgammafn(a_nu) + (a_nu - 1.0) * Elognu(j) - b_nu * Enu(j) +
          ga_entropy(a_q_nu(j), b_q_nu(j));
    } else {
      mat Gn(d, n);
      for (uword i = 0; i < d; i++) Gn.row(i) = sum((S.slice(i) * Z) % Z, 0);
      double quad = 0.0;
      for (uword t = 0; t < n; t++)
        quad += as_scalar(E.col(t).t() * Omega_t.slice(t) * E.col(t)) + dot(Omega_t.slice(t).diag(), Gn.col(t));
      elbo += -0.5 * nn * dd * LOG2PI - 0.5 * accu(mu_h.cols(1, n)) - 0.5 * quad;
      const double Nh = nn + 1.0;
      for (uword j = 0; j < d; j++) {
        double Elpsi = ig_elog(A_psi(j), B_psi(j));
        elbo += -0.5 * Nh * LOG2PI - 0.5 * Nh * Elpsi - 0.5 * std::log(k0) - 0.5 * Einv_psi(j) * EhQh(j)
          + 0.5 * Nh * (1.0 + LOG2PI) - 0.5 * logdetP_h(j)
          + a_om * std::log(b_om) - R::lgammafn(a_om) - (a_om + 1.0) * Elpsi - b_om * Einv_psi(j)
          + ig_entropy(A_psi(j), B_psi(j));
      }
    }
    for (uword j = 1; j < d; j++) {
      double jj = (double) j;
      vec sbd = Sb.slice(j).diag();
      vec mb2 = sbd.head(j) + square(Mb.row(j).head(j).t());
      elbo += -0.5 * jj * std::log(tau) - 0.5 * accu(mb2) / tau + 0.5 * jj + 0.5 * logdetSb(j);
    }
    for (uword j = 0; j < d; j++) {
      rowvec m2 = S.slice(j).diag().t() + square(M.row(j));
      rowvec Elogv, Einvv;
      if (prior == PRIOR_NORMAL) { Elogv = rowvec(dz, fill::value(std::log(ups))); Einvv = rowvec(dz, fill::value(1.0 / ups)); }
      else if (prior == PRIOR_HS) {
        Elogv = ig_elog(A_gam(j), B_gam(j)) + log(b_ups2.row(j)) - R::digamma(1.0);
        Einvv = Einv_gam(j) * Einv_ups2.row(j);
      } else { Elogv = Elog_ups.row(j); Einvv = Einv_ups.row(j); }
      elbo += -0.5 * accu(Elogv + Einvv % m2) + 0.5 * Dz + 0.5 * logdetS(j);
    }
    if (prior == PRIOR_LASSO) {
      double c0 = h1 * std::log(h2) - R::lgammafn(h1);
      for (uword j = 0; j < d; j++) for (uword k = 0; k < dz; k++)
        elbo += Elog_lam(j, k) - M_LN2 - 0.5 * Elam(j, k) * Eups(j, k) + Hups(j, k) +
          c0 + (h1 - 1.0) * Elog_lam(j, k) - h2 * Elam(j, k) + ga_entropy(a_lam(j, k), b_lam(j, k));
    } else if (prior == PRIOR_NG) {
      double c0 = h1 * std::log(h2) - R::lgammafn(h1);
      for (uword j = 0; j < d; j++) {
        for (uword k = 0; k < dz; k++)
          elbo += Hups(j, k) + c0 + (h1 - 1.0) * Elog_lam(j, k) - h2 * Elam(j, k) + ga_entropy(a_lam(j, k), b_lam(j, k));
        elbo += -accu(Elog_ups.row(j)) + std::log(h3) + logC_eta(j);
      }
    } else if (prior == PRIOR_HS) {
      const double dg1 = R::digamma(1.0);
      for (uword j = 0; j < d; j++) {
        for (uword k = 0; k < dz; k++) {
          double Elog_l = std::log(b_lamhs(j, k)) - dg1, Elog_u = std::log(b_ups2(j, k)) - dg1;
          elbo += -0.5 * Elog_l - LGAMMA_HALF - 1.5 * Elog_u - Einv_lamhs(j, k) * Einv_ups2(j, k) + ig_entropy(1.0, b_ups2(j, k))
            - LGAMMA_HALF - 1.5 * Elog_l - Einv_lamhs(j, k) + ig_entropy(1.0, b_lamhs(j, k));
        }
        double Elog_x = std::log(b_xi(j)) - dg1, Elog_g = ig_elog(A_gam(j), B_gam(j));
        elbo += -0.5 * Elog_x - LGAMMA_HALF - 1.5 * Elog_g - Einv_xi(j) * Einv_gam(j) + ig_entropy(A_gam(j), B_gam(j))
          - LGAMMA_HALF - 1.5 * Elog_x - Einv_xi(j) + ig_entropy(1.0, b_xi(j));
      }
    }

    // ----- convergence
    elboIter(it - 1) = elbo;
    vec newPar = join_vert(vectorise(M), vectorise(Mb));
    if (it > 1) {
      dElbo = std::fabs(elbo - elboOld) / std::max(std::fabs(elboOld), 1e-10);
      dPar = norm(newPar - oldPar) / std::max(norm(oldPar), 1e-10);
      if (dElbo < tolELBO && dPar < tolPar) converged = true;
    }
    if (trace > 0)
      Rcpp::Rcout << "iteration " << it << "  ELBO = " << elbo << "  rel. change ELBO = " << dElbo
                  << "  rel. change parameters = " << dPar << std::endl;
    oldPar = newPar;
    elboOld = elbo;
    if (converged) break;
  }

  // ---------------------------------------------------------------- output
  Rcpp::List out;
  if (!sv) {
    out["Omega_hat"] = Omega;
    out["a_q_nu"] = a_q_nu;
    out["b_q_nu"] = b_q_nu;
    out["mu_q_nu"] = Enu;
  } else {
    cube Sigma_t(d, d, n);
    for (uword t = 0; t < n; t++) Sigma_t.slice(t) = inv_sympd(Omega_t.slice(t));
    out["Omega_hat"] = Omega_t;
    out["Sigma_hat"] = Sigma_t;
    out["mu_q_nu"] = Enu_t;
    out["mu_q_h"] = mu_h;
    out["sigma2_q_h"] = s2_h;
    out["a_q_psi"] = A_psi;
    out["b_q_psi"] = B_psi;
  }
  out["Mu_q_beta"] = Mb;
  out["Sigma_q_beta"] = Sb;
  out["Mu_q_theta"] = M;
  out["Sigma_q_theta"] = S;
  if (prior == PRIOR_LASSO || prior == PRIOR_NG) {
    out["E_ups"] = Eups;
    out["E_inv_ups"] = Einv_ups;
    out["E_lambda"] = Elam;
    if (prior == PRIOR_NG) out["E_eta"] = Eeta;
  }
  if (prior == PRIOR_HS) {
    out["E_inv_ups2"] = Einv_ups2;
    out["E_inv_gamma2"] = Einv_gam;
  }
  out["lowerBoundIter"] = elboIter.head(it);
  out["lowerBound"] = elboIter(it - 1);
  out["iterations"] = it;
  out["convergence"] = converged ? 1 : 0;
  return out;
}
