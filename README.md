# vbmlr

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

```r
install.packages("remotes")
remotes::install_github("whitenoise8/vbmlr")
```

## Citation

```r
citation("vbmlr")
```

## Issues and contact

Please open an issue on GitHub, or write to *nicolas.bianco@kit.edu*.
