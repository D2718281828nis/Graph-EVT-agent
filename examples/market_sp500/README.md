# Market: days of extreme loss in the S&P 500

A day of extreme market loss is an extreme event of the **common mode**, the part of the move shared by all stocks.
"Where" asks which sectors carried a loss beyond what their exposure to the market explains.

```bash
python examples/market_sp500/fetch.py   # prices (Kaggle camnugent/sandp500 via byte copies) and GICS sectors, MD5 checked
python examples/market_sp500/run.py     # about 5 s
```

**Data.**
- 470 stocks with a full history, 2013-02-11 … 2018-02-07.
- Daily log returns. Seven returns with |R| > 0.5 (corporate actions and one price error) are replaced by that
  day's intraday return.
- The background is the first 500 trading days; the test period is the 758 days after it.

## The procedure, step by step

| Step | Tool | Parameters | Why |
|---|---|---|---|
| 1 indicator | `indicator.common_mode` | L = −mean return over the 470 stocks | the loss shared by the whole market |
| 5 threshold | `threshold.pot` | GPD over the 0.9 quantile of the background, γ = 0.998 | one day exceeds it with probability 0.002 under the background tail |
| 6 events | `events.exceedances` | r = 1 (every extreme day) | a market crash is one day, not a run |
| 6 clusters | `events.decluster` | gaps 1, 5, 10, 20, 40 days; Poisson p against the expected count | extreme days come in clusters; θ estimates the extremal index |
| 5–6 weekly | `threshold.gev_block`, `events.exceedances` | GEV on weekly maxima (block 5), γ 0.99 | the block-maxima view of the same series |
| 7 calibration | `calibration.exceedance_curve` | γ from 0.9 to 0.9999 | observed against expected days |
| 8 where | `where.thresholds`, `where.footprint`, `where.residual_z`, `data.group_mean`, `where.agreement` | each stock's own POT threshold (0.9, 0.99); footprint = share of a sector's stocks over threshold on the peak day; residual z = loss beyond β × market loss, β and sd from the 60 days before the episode; sectors ≥ 10 stocks | which sectors carried the event beyond the market |
| 9 graph | `graph.groups` | sector cliques | the structural graph of the market |

## Result (frozen in `expected.json`)

| | Value |
|---|---|
| POT threshold on L | 0.026887 |
| Extreme days | **7** against 1.516 expected: 2015-08-21, 2015-08-24, 2015-09-01, 2015-09-28, 2016-06-24, 2016-09-09, 2018-02-05 |
| Clusters (gap 5) | 6, θ = 0.86, Poisson p = 0.005 |
| Extreme weeks (GEV) | 2015-08-19, 2016-06-20 |

**γ curve.** The table shows observed and expected extreme days over the 758 test days.

| γ | 0.9 | 0.95 | 0.97 | 0.99 | 0.995 | 0.998 | 0.999 | 0.9995 | 0.9999 |
|---|---|---|---|---|---|---|---|---|---|
| Observed | 68 | 44 | 26 | 14 | 9 | 7 | 4 | 3 | 3 |
| Expected | 75.8 | 37.9 | 22.7 | 7.6 | 3.8 | 1.5 | 0.76 | 0.38 | 0.08 |

Up to γ 0.97, observed and expected days agree. Further into the tail, the test period has more extreme days than
the background tail predicts. That excess is the event.

**"Where"** for each episode: Spearman ρ between the sectors' footprint and their residual z.

| Episode (peak) | ρ |
|---|---|
| 2015-08 (08-24) | 0.79 |
| 2016-06 (06-24) | 0.95 |
| 2016-09 (09-09) | 0.95 |
| 2018-02 (02-05) | 0.56 |

All four are positive (sign test p = 0.062, since there are only four events). There is no independent label of a
market "source", so this agreement shows only that the answer is consistent, not that it is correct.
