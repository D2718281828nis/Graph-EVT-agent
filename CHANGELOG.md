# Changelog

All notable changes to this project are documented here. Versions follow
[semantic versioning](https://semver.org/).

## [0.3.0] – 2026-12-28

One ten-step procedure for extreme events, with every mathematical method as a tool of the agent, and three worked
examples that reproduce published numbers. Everything new is additive: `GraphEVTPipeline` and the 0.2.0 API are
unchanged.

### Added

- `graph_evt_agent.tools`:
  - `Param`, `Tool`, `ToolCall` and `ToolRegistry`: parameter schemas, validation, `describe()` as JSON and a trace
    of every call;
  - `default_registry()`, with about 55 tools grouped by step:
    - `signal.*`: band-pass with notch and decimation, chunked for long records; AR fit and innovations;
    - `indicator.*`: DWT band energy, DFA (log F and α), log spectrum and rhythm peak, Kuramoto order parameter per
      channel group, Ledoit–Wolf Mahalanobis distance with per-unit contributions, common mode;
    - `background.artifact_mask`;
    - `scale.*`: robust z, standard z, the recent past;
    - `smooth.trailing_mean`, `aggregate.over_units`;
    - `threshold.*`: GEV on block maxima with Šidák over series, POT/GPD, Šidák;
    - `events.*`: any above, runs, alarms, exceedances, rescue path, declustering;
    - `calibration.*`: run probability, exceedance curve;
    - `where.*`: latency, unit thresholds, footprint, residual z beyond the common mode, Spearman agreement, sign
      test, cascade, `rank_sources`;
    - `graph.*`: scalp 10–20 adjacency, group adjacency, dependence graphs, the graph-value rule (a)–(c) with the
      Nadeau–Bengio corrected test;
    - `model.*`: GNN/GAT fitted together with the empty graph, occlusion;
    - `data.*`.
- `graph_evt_agent.procedure`:
  - `Step` and `ProcedureSpec`, with JSON round-trip, SHA-256 hash, validation and `legacy_v02`;
  - `ProcedureAgent`: a frozen spec, `expected_hash`, input checksums and a trace;
  - `ProcedureResult.evidence()`;
  - `SpecAdvisor`: an LLM proposes a spec from the tool schema and the background only.
- `graph_evt_agent.presets`:
  - `engine_cmapss`, `market_sp500`, `brain_scalp_eeg`;
  - `GAMMAS`.
- `graph_evt_agent.datasets`:
  - checksum-verified downloads with a local cache (`$GRAPH_EVT_DATA`);
  - C-MAPSS, S&P 500 and Siena loaders;
  - `EDFRecord`, a lazy, memory-mapped EDF reader (in `tools.signal`).
- `graph_evt_agent.worked_examples`: `engine()`, `market()`, `brain()` and `compare()`.
- `evaluation.score_events`, `chance_hit_probability`, `chance_p`.
- `visualization`: `plot_ratio_events`, `plot_calibration`, `plot_where_units`, `plot_graph_where`.
- `examples/engine_cmapss`, `examples/market_sp500`, `examples/brain_siena`:
  - `fetch.py`, `run.py`, `expected.json` and a README each;
  - all frozen numbers are reproduced (engine 29/29 including the γ curve, market 23/23, brain 7/7 with all 37
    events identical).
- Notebooks:
  - `06_procedure_tools_graph`;
  - `07_engine_cmapss`, `08_market_sp500`, `09_brain_siena`;
  - a procedure section at the end of `01`.
- `docs/PROCEDURE.md`: the math of each step, and how the graph approach answers "when" and "where".
- Tests:
  - `tests/test_tools.py`, `tests/test_procedure.py`;
  - `tests/test_examples_data.py`, marked `data` and skipped by default (`pytest -m data`).

### Changed

- The version is 0.3.0.
- The README, `PIPELINE.md` and `OVERVIEW.md` describe the procedure and the tools.

## [0.2.0] – 2026-12-09

EVT detection with DFA and onset refinement for one-channel (1-D) series. Everything new is
opt-in; with `onset=None` (default) and on the n-D route the output is bitwise identical to
0.1.0.

### Added

- `graph_evt_agent.onset`:
  - `DFAOnsetConfig`: a frozen, validated config with `scales`, `window`, `ar_order`,
    `statistic`, `rule`, `tail_quantile`, `alarm_probability`, `persistence`, `lookback`,
    `refine`, `calibration`, `n_bootstrap` and `random_state`.
  - `rolling_dfa`: causal DFA-1 on baseline-AR innovations in a trailing window. It returns
    log F(s), α and the statistic S_t.
  - `dfa_indicator`: the robust z-score D_t against windows that lie fully inside the
    baseline.
  - `detect_dfa`: POT/GPD on D_t through the same code path as amplitude EVT, combined with
    the amplitude alarm by `rule`:
    - `"amplitude"`;
    - `"dfa"`;
    - `"either"`, with a Šidák split γ_each = γ^{1/2};
    - `"both"`, where the two alarms must come within `window` samples of each other.
  - `refine_onset`: the after-minus-before contrast C(τ) of the DFA statistic behind the
    alarm. It is accepted above a POT/GPD threshold; otherwise the onset falls back to
    τ_r − r + 1.
  - `energy_cusum_onset`: Page's CUSUM on AR-innovation energy. It is a simple competitor,
    used in the benchmark.
- `models`: `RollingDFA`, `DFADetection` and `OnsetEstimate`.
- `evt.pot_threshold`, `evt.persistent_runs` and `evt.first_persistent_run`: the threshold and
  persistence logic shared by amplitude EVT and DFA EVT.
- `synthetic`:
  - `fractional_gaussian_noise`, exact by Davies–Harte;
  - `make_hurst_burst_episode`, a low-magnitude burst with a changed Hurst exponent on a
    white, AR(1) or periodic background.
- `GraphEVTPipeline(..., onset=DFAOnsetConfig(...))`. On the 1-D route the planner adds the
  actions `detect_dfa` and `refine_onset`, and `PipelineResult.onset` holds the estimate.
- `EvaluationOrchestrator`:
  - `CaseEvaluation` gains `onset_time`, `onset_error`, `alarm_delay`, `onset_method` and
    `rule_outcomes`;
  - `summary()` gains the mean and median |onset error|, `onset_within_8`, `onset_within_16`,
    the alarm delay, and the detection, early-alarm and false-alarm rates of each rule.
  - All of these are filled only when the pipeline has an `onset` config.
- `EVTAgentTeam`: the evidence gains an `onset` block, and the pipeline verdict gains
  `onset_time`, when the pipeline has an `onset` config.
- `scripts/benchmark_dfa_onset.py` and its report `docs/benchmarks/dfa_onset.md`.
- Notebook `notebooks/05_dfa_evt_1d.ipynb`.
- `tests/test_onset.py`, and a v0.1.0 reference fixture
  (`tests/fixtures/reference_v010.npz`) for the bitwise backward-compatibility test.

### Changed

- `evt.detect` now calls `pot_threshold` and `first_persistent_run`. Its results are
  unchanged: all 134 stored v0.1.0 arrays compare bitwise equal.
- With an `onset` config, the 1-D outcome in `EvaluationOrchestrator` is scored on the
  combined alarm of the chosen rule. The outcome classes themselves are unchanged.
- `scripts/build_notebooks.py` gains `--only PREFIX`.
- The code base is clean under ruff's default rules (import order, unused imports, documented
  `noqa`). The generated notebooks are excluded from ruff; their generator is linted.
- Version 0.1.0 → 0.2.0.

### Unchanged by default

- `GraphEVTPipeline(...)` without `onset`: every field of `run_detailed` is unchanged,
  including the plan, the detection, the graph and the ranking. The test compares them
  bitwise with outputs stored from 0.1.0.
- The n-D route ignores `onset`, and its outputs are bitwise identical with or without it.
- `EvaluationReport.to_records()` and `summary()` have no new keys without `onset`.
- The `EVTAgentTeam` prompts and verdict are the same without `onset`. `report.result` gains
  an `"onset": None` key.

### Design change against the original plan

- **The DFA thresholds use bootstrap calibration.** The plan fitted the POT/GPD threshold of
  D_t on the baseline windows themselves. Those windows overlap, so they are strongly
  autocorrelated: a 400-sample baseline holds only about 400 / w independent windows. On
  event-free data, 2.9 % of post-baseline samples exceeded the 0.999 threshold, against a
  nominal 0.1 %.
  - The default `calibration="bootstrap"` fits the same POT/GPD on independent windows
    resampled from the baseline AR innovations. The exceedance rate falls to about 0.3 %.
  - The contrast threshold of `refine_onset` uses the same scheme.
  - `calibration="baseline"` keeps the original rule, for comparison.

### Known limitations

- Without whitening, DFA saturates on smooth oscillations: α ≈ 1.7–2 for every window. Keep
  `ar_order > 0` for oscillatory backgrounds.
- α from a short window is noisy. In one window of 1024 samples, sd(α) ≈ 0.04 for white noise
  and 0.07 for a random walk. Small scales (s = 4) bias α up by about 0.05.
- D_t is built from overlapping windows, so exceedances cluster. The independent-exceedance
  ARL₀ formula does not hold, and the persistence rule adds little. Measure the false-alarm
  rate on a known-normal stretch.
- At small scales, log F(s) is close to a detrended variance. In the benchmark, a plain energy
  CUSUM refinement does as well as DFA refinement (see the report).
- Refinement looks up to `window − 1` samples past the alarm decision, so the refined onset
  is not available online.
- On pulses shorter than the window, the contrast is flat, so refinement drifts early and is
  worse than the persistence correction. Use `refine=False` or rule `"amplitude"` for such
  events.
- The Šidák split assumes that the two indicators are independent. They see the same
  samples, so it is an approximation.

## [0.1.0]

First release: leakage-safe POT/GPD detection, baseline graphs, transparent source ranking,
GNN/GAT, episode labelling, evaluation orchestration and LLM reviewer agents.
