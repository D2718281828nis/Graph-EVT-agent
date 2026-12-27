# Engine: approach to failure in turbofan engines (C-MAPSS FD001)

The approach to failure is an extreme event of the engine's **joint sensor state**, measured against its own healthy
first cycles. "Where" asks which sensors, and which modules, move first and beyond the common drift.

```bash
python examples/engine_cmapss/fetch.py   # train_FD001.txt from byte copies of NASA C-MAPSS, MD5 checked
python examples/engine_cmapss/run.py     # about 3.5 min (100 engines, then the γ curve at 9 levels)
```

**Data.**
- NASA C-MAPSS FD001 (DOI 10.5281/zenodo.15346912): 100 engines run to failure, 128–362 cycles each.
- 14 informative sensors. The other 7 are constant in FD001.
- The background is cycles 1–60 of each engine.

## The procedure, step by step

| Step | Tool | Parameters | Why |
|---|---|---|---|
| 1 indicator | `indicator.mahalanobis` | distance from the mean of cycles 1–60, Ledoit–Wolf precision | the precision matrix is a weighted graph of partial correlations: the indicator reads the whole sensor graph at once |
| 5 threshold, path 1 | `threshold.gev_block` | GEV on maxima of 3-cycle blocks of the background, γ 0.99 | a slowly drifting indicator: block maxima are the EVT unit |
| 6 events, path 1 | `events.alarms` | 2 blocks in a row after the background | one noisy block must not alarm |
| 5–6 path 2 | `threshold.pot`, `events.alarms` | GPD over the 0.8 quantile, γ 0.999; 3 cycles in a row | the peaks-over-threshold view of the same indicator |
| 7 healthy check | the same steps, refitted | indicator and thresholds on cycles 1–30, alarms counted on 31–60 | the false-alarm rate on cycles known to be healthy |
| 7 calibration | the GEV path at a γ grid | share of engines with a false alarm against P(run of 2 among 10 blocks) | does γ mean what it says? |
| 3 where | `scale.standard_z` | z of each sensor against cycles 1–60 | |
| 8 where | `where.latency`, `where.thresholds`, `where.footprint`, `where.residual_z`, `where.agreement` | latency: own GEV threshold, 3 blocks of 3 cycles in a row; footprint over the last 30 cycles; residual z beyond β × the mean of all sensors | which sensors carry the event beyond the common drift |
| 9 graph | `graph.groups`, `where.cascade` | modules Fan, LPC, HPC, Burner, HPT, LPT; sensors joined within a module and along the gas path | recruitment order along the engine |

## Result (frozen in `expected.json`)

| | GEV (block 3, r 2) | POT (u 0.8, r 3) |
|---|---|---|
| Engines alarmed before failure | **100 / 100** | **99 / 100** |
| Median lead (cycles before failure) | 98 | 76 |
| Engines with a false alarm on healthy cycles 31–60 | 35 / 100 | 7 / 100 |

**γ curve (GEV path).** Detection before failure is 1.0 at every γ. The share of engines with a false alarm on
healthy cycles:

| γ | 0.9 | 0.95 | 0.97 | 0.99 | 0.995 | 0.998 | 0.999 | 0.9995 | 0.9999 |
|---|---|---|---|---|---|---|---|---|---|
| Share | 0.67 | 0.50 | 0.47 | 0.35 | 0.30 | 0.30 | 0.28 | 0.28 | 0.26 |

The observed rate stays far above the nominal one (0.0009 at γ 0.99). The healthy cycles of a real engine already
drift, so a threshold fitted on 30 cycles cannot keep its nominal level.

**"Where."** Footprint and residual z agree (ρ > 0) in **99 of 100 engines**, median ρ 0.62.

In the example engine (#26, 199 cycles, the one closest to the median life):
- the first sensors to cross are Nc, NRc, T50, W32 and P30;
- the earliest module is HPC;
- ρ = 0.67.

An independent label exists for FD003: the fault signature, HPC or fan. Against it, the dissertation found:

| Method | Engines matching the label (of 100) |
|---|---|
| Recruitment cascade | 52 |
| GNN, by occluding a module | 87 |
| Always guessing the majority class | 56 |

On the grouped split, no edge hypothesis has beaten the empty graph. In the GAT, AUPRC was 0.943 on the empty graph
and 0.939 on the physical graph.
