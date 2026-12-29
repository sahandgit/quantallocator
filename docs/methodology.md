# QuantAllocator methodology

## Problem and contribution
A research prototype comparing transparent long-only allocation rules on US industry portfolio returns. Distinguishing engineering contribution: jointly apply covariance diagonal shrinkage, a recent-regime covariance blend, a bounded momentum tilt, and a drift-aware turnover regularizer, then assess the selected specification with chronological validation and net-of-cost holdout. Every element is established; no academic priority or guaranteed performance is asserted.

For history H of 252 daily observations, let S be its sample covariance and R be 63-day covariance. C=(1-s)S+sR. The estimate is 0.75 C + 0.25 diag(C) + small identity jitter. Optimize
min_w 0.5 * 252 w^T C_shrunk w - m * (252 mean(H[-126:]))^T w + lambda * sum(sqrt((w_i-w_prev_i)^2+1e-8)-1e-4),
with sum(w)=1, 0<=w_i<=0.25. SLSQP starts from equal weights and any failed fit falls back to equal weight, with counts exposed. The cap applies **at rebalancing**, not to drifted weights between trades. No leverage/short positions or cash allocation. Momentum is a noisy annualized trailing average, not a forecast with guaranteed predictive power.

Monthly rebalancing: for observed return on day t, historical information stops on day t-2; trade at t-1 close. Drifted weights computed from observed previous return inform transaction penalty but not signals. Gross return w^T r. Cost c = bps/10000 times full L1 turnover, and net growth = (1-c)(1+r_gross). Full L1 counts both buys and sells; initial cash-to-portfolio turnover is one. Subsequent weights drift as w_i(1+r_i)/(1+w^T r). Real implementation would face bid-ask spread, latency, tax and impact; long-run daily industry composites are not investable instruments.

## Chronological research
1998–1999 warm-up; 2000–2010 development period; predetermined candidate grid, 2011–2015 validation picks maximum net Sharpe using zero risk-free hurdle (annual arithmetic mean / sample annual vol). 2016–2025 final holdout for only locked candidate and fixed equal weight, shrunk min variance and stress/no-momentum baselines. Grid and date split are engineering design choices, not pre-registered external research. Daily forecasts throughout are causal, overlapping rolling training histories are intentional. Backtest continues holdings across period boundaries; no artificial reset trade. Full history is read to construct the data object, never to fit future-dependent parameters. No model selection based on final metrics. Stress slices: COVID selloff/rebound 2020-02-19–2020-04-30 and calendar 2022. Cost sensitivity 0/10/30/50 bps, not retuned on holdout. Report compounded annual return, volatility, arithmetic Sharpe, peak-to-trough drawdown including initial wealth, annual full-L1 turnover and sum of cost fractions (not dollar cost). Stress segment annualizations are unstable, prefer terminal wealth/drawdown for short intervals.

## Limitations
Uses one sector universe, historical published composites, constant cash-free constraints and simplified cost assumptions. CRSP data are revised and are not point-in-time executable products; underlying universe construction is not replicated. No factor attribution, delisting remediation, formal data-snooping correction, model-selection-adjusted confidence intervals, taxes, or market impact. Risk controls here are covariance/weight/turnover controls, not realized loss guarantees. No investment advice or performance promise.

## References
- [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), source methodology and industry portfolio data.
- Ledoit and Wolf (2004), A well-conditioned estimator for large-dimensional covariance matrices, Journal of Multivariate Analysis 88(2), 365–411. [DOI](https://doi.org/10.1016/S0047-259X(03)00096-4). This implementation uses fixed diagonal shrinkage, not their optimal estimator.
- [SciPy SLSQP documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html).

Selected-minus-baseline zero-rate Sharpe spread uncertainty: 500 seeded paired circular block bootstrap replicates (20 trading-day blocks), sampling the same indices across strategies to retain contemporaneous dependency. Percentile bounds are conditional on the realized holdout strategy return paths, not resimulated reallocations, and do not cover model selection, regime change or longer dependence. Interpret as sensitivity, not a formal hypothesis test.
