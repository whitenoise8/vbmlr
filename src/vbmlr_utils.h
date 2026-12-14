// Numerical helpers for vbmlr: Bessel functions, moments of the GIG,
// inverse-gamma and gamma distributions, the optimal density of the
// Normal-Gamma shape parameter eta, and O(n) tridiagonal algebra for the
// stochastic-volatility block.
#ifndef VBMLR_UTILS_H
#define VBMLR_UTILS_H

#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>

namespace vbmlr {

const double LOG2PI = std::log(2.0 * M_PI);
const double LGAMMA_HALF = 0.5 * std::log(M_PI);   // lgamma(1/2)

// ---------------------------------------------------------------------------
// log K_nu(x), x > 0, computed on the exponentially scaled scale so that it
// neither underflows for large x nor (in most cases) overflows for small x.
// ---------------------------------------------------------------------------
inline double log_besselK(double nu, double x) {
  double v = std::fabs(nu);                    // K_{-nu} = K_nu
  double val = R::bessel_k(x, v, 2.0);         // exp(x) * K_v(x)
  if (std::isfinite(val) && val > 0.0) return std::log(val) - x;
  if (x < 1.0) {                               // small-x asymptotics
    if (v > 0.0) return R::lgammafn(v) - M_LN2 + v * std::log(2.0 / x);
    return std::log(-std::log(x / 2.0) - 0.5772156649015329);
  }
  return 0.5 * std::log(M_PI / (2.0 * x)) - x; // large-x asymptotics
}

// d/dnu log K_nu(x) by central differences
inline double dlog_besselK_dnu(double nu, double x) {
  double h = 1e-5 * std::max(1.0, std::fabs(nu));
  return (log_besselK(nu + h, x) - log_besselK(nu - h, x)) / (2.0 * h);
}

// Moments of GIG(p, a, b), density proportional to
// x^(p-1) exp(-(a x + b / x) / 2), a, b > 0.
struct GIGmoments {
  double Ex, Einv, Elog, entropy;
};

inline GIGmoments gig_moments(double p, double a, double b, bool with_dlog = true) {
  GIGmoments m;
  double w = std::sqrt(a * b);
  double lk = log_besselK(p, w);
  double lk1 = log_besselK(p + 1.0, w);
  double ratio = std::exp(lk1 - lk);
  m.Ex = std::sqrt(b / a) * ratio;
  m.Einv = std::sqrt(a / b) * ratio - 2.0 * p / b;
  m.Elog = 0.5 * std::log(b / a) + (with_dlog ? dlog_besselK_dnu(p, w) : 0.0);
  double logZ = M_LN2 + lk + 0.5 * p * std::log(b / a);
  m.entropy = logZ - (p - 1.0) * m.Elog + 0.5 * (a * m.Ex + b * m.Einv);
  return m;
}

// Inverse-gamma IG(a, b) (shape, scale): E[log x], entropy.
inline double ig_elog(double a, double b) { return std::log(b) - R::digamma(a); }
inline double ig_entropy(double a, double b) {
  return a + std::log(b) + R::lgammafn(a) - (1.0 + a) * R::digamma(a);
}
// Gamma Ga(a, b) (shape, rate): E[log x], entropy.
inline double ga_elog(double a, double b) { return R::digamma(a) - std::log(b); }
inline double ga_entropy(double a, double b) {
  return a - std::log(b) + R::lgammafn(a) + (1.0 - a) * R::digamma(a);
}

// ---------------------------------------------------------------------------
// Optimal density of the Normal-Gamma shape parameter eta (Proposition B.3.3):
//   q(eta) proportional to exp{ D (eta log eta - lgamma(eta)) - c eta }.
// Returns E[eta] and log of the normalising constant. The integral is done on
// u = log(eta) with Simpson's rule over the region holding the mass, after
// locating the mode, and with a max-shift to avoid overflow.
// ---------------------------------------------------------------------------
struct EtaMoments {
  double mean, logC;
};

inline double eta_logkernel(double x, double D, double c) {
  return D * (x * std::log(x) - R::lgammafn(x)) - c * x;
}

inline EtaMoments eta_moments(double D, double c) {
  // Integrability requires c > D (see the proof of Proposition B.3.3)
  if (!(c > D)) c = D * (1.0 + 1e-8) + 1e-10;
  // Mode in x: log x - digamma(x) = c / D - 1, LHS decreasing in x
  double r = c / D - 1.0, lo = -40.0, hi = 40.0;
  for (int it = 0; it < 200; it++) {
    double mid = 0.5 * (lo + hi);
    if (mid - R::digamma(std::exp(mid)) > r) lo = mid; else hi = mid;
  }
  double u0 = 0.5 * (lo + hi);
  auto G = [&](double u) { return eta_logkernel(std::exp(u), D, c) + u; };
  double G0 = G(u0);
  // Bracket the region where the log integrand is within 50 of the mode
  double uL = u0, uR = u0, step = 0.01;
  while (G(uL) - G0 > -50.0 && uL > -60.0) { uL -= step; step *= 1.5; }
  step = 0.01;
  while (G(uR) - G0 > -50.0 && uR < 60.0) { uR += step; step *= 1.5; }
  const int N = 2000;                                // even
  double h = (uR - uL) / N;
  arma::vec Gu(N + 1), u(N + 1);
  for (int i = 0; i <= N; i++) { u(i) = uL + i * h; Gu(i) = G(u(i)); }
  double M = Gu.max();
  double I0 = 0.0, I1 = 0.0;
  for (int i = 0; i <= N; i++) {
    double w = (i == 0 || i == N) ? 1.0 : ((i % 2) ? 4.0 : 2.0);
    double f = std::exp(Gu(i) - M);
    I0 += w * f;
    I1 += w * f * std::exp(u(i));
  }
  EtaMoments out;
  out.mean = I1 / I0;
  out.logC = M + std::log(I0 * h / 3.0);
  return out;
}

#ifdef VBMLR_LEGACY
// Version 1.0 behaviour: integral on the fixed range [0, 10]
inline EtaMoments eta_moments_legacy(double D, double c) {
  const int N = 200000;
  double h = 10.0 / N, I0 = 0.0, I1 = 0.0;
  for (int i = 1; i <= N; i++) {
    double x = i * h;
    double w = (i == N) ? 1.0 : ((i % 2) ? 4.0 : 2.0);
    double f = std::exp(eta_logkernel(x, D, c));
    I0 += w * f;
    I1 += w * f * x;
  }
  EtaMoments out;
  out.mean = I1 / I0;
  out.logC = std::log(I0 * h / 3.0);
  return out;
}
#endif

// ---------------------------------------------------------------------------
// Symmetric tridiagonal P with diagonal a and constant off-diagonal b.
// Gives P^{-1} g, the diagonal and first super-diagonal of P^{-1} and
// log|P|, all in O(n) through the forward/backward pivots of P.
// ---------------------------------------------------------------------------
struct TriResult {
  arma::vec x, diag_inv, offdiag_inv;
  double logdet;
};

inline TriResult tridiag_solve(const arma::vec& a, double b, const arma::vec& g) {
  const arma::uword N = a.n_elem;
  arma::vec r(N), s(N), z(N);
  r(0) = a(0);
  for (arma::uword i = 1; i < N; i++) r(i) = a(i) - b * b / r(i - 1);
  s(N - 1) = a(N - 1);
  for (arma::uword i = N - 1; i-- > 0;) s(i) = a(i) - b * b / s(i + 1);
  TriResult out;
  out.x.set_size(N);
  z(0) = g(0);
  for (arma::uword i = 1; i < N; i++) z(i) = g(i) - (b / r(i - 1)) * z(i - 1);
  out.x(N - 1) = z(N - 1) / r(N - 1);
  for (arma::uword i = N - 1; i-- > 0;) out.x(i) = z(i) / r(i) - (b / r(i)) * out.x(i + 1);
  out.diag_inv = 1.0 / (r + s - a);
  out.offdiag_inv.set_size(N - 1);
  for (arma::uword i = 0; i + 1 < N; i++) out.offdiag_inv(i) = -b * out.diag_inv(i) / s(i + 1);
  out.logdet = arma::accu(arma::log(r));
  return out;
}

} // namespace vbmlr

#endif
