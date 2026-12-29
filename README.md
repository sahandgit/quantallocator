# QuantAllocator

A systematic quantitative portfolio research project: compare long-only US industry allocation policies using chronological validation, drift-aware trades, cost assumptions, covariance regularization and an explicit final holdout. Intended for quant research and risk engineering education, **not investment advice or executable trading recommendations**.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
quantallocator run --data synthetic --out outputs
python -m pytest -q
```

For real data:
```bash
quantallocator fetch
quantallocator run --data real --out outputs-real
```

The CLI produces JSON and aggregate CSV, equity and drawdown, allocation and transaction cost plots, plus local per-day metric and weight CSVs. Only aggregate analysis is included in the repository; no publisher archive or daily records are distributed. See [data attribution](docs/data.md) and [methods](docs/methodology.md).

## Architecture

- `data.py`: publisher ZIP parser, provenance hashes, deterministic synthetic fixture.
- `core.py`: covariance estimator and constrained solver, lagged backtester, chronological model selection, stress and paired block-bootstrap diagnostics.
- `cli.py`: reproducible experiment and plots.
- `tests/`: constraints, positive-definiteness, no lookahead, signal lag, drift/cost accounting, metrics, paired uncertainty and full command entry point.
- GitHub Actions test workflow; MIT-licensed original code. AI-assisted development.

## Validation design

- 1998–1999 warm-up, 2000–2010 development, 2011–2015 candidate selection, 2016–2025 final holdout, no tuning on holdout.
- Long only, fully invested, maximum 25% at rebalance; exposure may drift above cap between rebalances.
- 252-day trailing covariance, fixed diagonal shrinkage, 63-day regime blend, trend tilt and drift-aware trading regularizer.
- Two-day signal lag, monthly rebalancing at prior close, default 10 bps per full L1 turnover (both buys and sells), costs compounded.
- Comparators: equal-weight, diagonal-shrunk minimum variance, robust no-momentum. Stress windows (COVID and 2022), cost sensitivity and paired circular block bootstrap of holdout Sharpe spreads.
- The distinctive component is an engineering integration, not a novel academic theorem or optimizer. Portfolio constituents are historical industry return composites, not traded instruments.

## Actual results

See generated benchmark results below and the methodology limitations.

Actual Kenneth French 12 industry daily value-weighted return run, archive October 2026 CRSP snapshot, 7,043 observations from 1998–2025. Validation selected the momentum candidate `robust_a` (validation Sharpe 1.037, highest of the three prespecified momentum configurations). The no-momentum reference actually performed better in validation; retained as a comparator rather than relabelled as a selected model.

| Holdout 2016–2025 (2,514 days) | Annual return | Annual vol | Zero-hurdle Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| Equal | 12.93% | 17.56% | 0.781 | −36.66% |
| Minimum variance | 8.62% | 14.65% | 0.638 | −31.27% |
| Robust, no momentum | 8.82% | 14.73% | 0.648 | −31.96% |
| Selected robust | 9.30% | 14.88% | 0.672 | −32.11% |

The selected robust rule reduced realized volatility and drawdown relative to equal weight, at the cost of lower return and Sharpe. It had a higher Sharpe than min variance, but the paired bootstrap 95% percentile interval for the spread was [−0.062, 0.124]; this does not establish outperformance. Versus equal weight the spread was −0.109 [−0.342, 0.139]. No optimizer fallback in these four runs. These are historical hypothetical results and do not establish future efficacy.

![Holdout equity and drawdown](example_output/holdout.png)

![Selected allocation](example_output/weights.png)

![Cost sensitivity](example_output/cost.png)

The [full summary](example_output/summary.json) contains the selection comparison, stress slices, sensitivity and bootstrap intervals; [aggregate holdout metrics](example_output/metrics.csv) are also available.
