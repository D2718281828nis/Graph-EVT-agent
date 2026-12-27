# Graph EVT Agent: capabilities and user guide

This guide summarizes what the `graph-evt-agent` package (0.1.0–0.3.0) can do and
how to use each part.

> **New in 0.3.0:** every method is a **tool of the agent** (wavelet band energy, rhythm peak, DFA, Kuramoto
> synchrony, Mahalanobis with Ledoit–Wolf, the common mode, artifact masks, robust z and the recent past, GEV and POT
> thresholds, run rules, rescue paths, declustering, calibration, and the "where" measures: latency, footprint,
> residual z, agreement, cascade). A `ProcedureAgent` runs a frozen, hashed ten-step plan with a full trace. Three
> worked examples (brain, engine, market) reproduce published numbers. See [PROCEDURE.md](PROCEDURE.md),
> [`examples/`](../examples) and notebooks 06–09. It complements the Russian [README](../README.md) and the
detailed design notes in [PIPELINE.md](PIPELINE.md).

## In one paragraph

Give the package a multichannel time series (CSV, EDF/BDF, NumPy array,
DataFrame, or dict) whose first `baseline_size` samples are "quiet" background.
It will (1) detect **when** a persistent extreme episode starts, using
extreme-value theory (POT/GPD); (2) build a **graph hypothesis** of how channels
are associated, from the background only, using AR innovations, DFA/cross-DFA,
or wavelet-phase Kuramoto synchrony; (3) **rank which channel** most likely
responded first and strongest; (4) optionally apply a **trained GNN/GAT** to
produce learned source probabilities and an episode-specific attention graph;
and (5) optionally have a team of **LLM reviewer agents** (Mistral, or any
provider you plug in) explain and audit the numeric result in plain language.

All numbers come from deterministic NumPy/SciPy code. The LLM layer only
explains results; it never changes thresholds, edges, or rankings.

```
input ──► InputInspector ──► PipelinePlanner ──► EVT (POT/GPD)
                                                   │ detected & n-D?
                                                   ▼
                          baseline graph: AR | DFA | Kuramoto-wavelet | ensemble
                                                   ▼
                          transparent source ranking ──► [optional] GNN + GAT
                                                   ▼
                          [optional] EVTAgentTeam: input → EVT → graph →
                                     localization reviewers → coordinator
```

## Capability map

| Component | Module | What it does | Key output |
| --- | --- | --- | --- |
| Loading | `io.py` | Wide CSV (with timestamp column auto-detect, ISO-8601 or numeric time) and EDF/EDF+/BDF via `pyEDFlib` | `TimeSeriesInput` |
| Input inspection | `input.py` | Normalizes to `[time, channel]`, validates names, timestamps, regular sampling, missing values (`error` / `drop_rows` / `interpolate`) | `InputProfile` |
| Orchestration | `planner.py` | Deterministic plan → act → observe state machine: chooses 1-D vs n-D route, checks baseline stationarity, records completed steps and why it stopped | `PipelinePlan` |
| EVT detection | `evt.py` | Robust median/MAD standardization on the baseline, Top-k aggregate indicator, GPD tail fit, first run of `persistence` exceedances | `EVTDetection` |
| 1-D DFA detection and onset | `onset.py` | Opt-in: causal rolling DFA of baseline-AR innovations, POT/GPD on its robust z-score, `amplitude`/`dfa`/`either`/`both` rules, onset refinement from the DFA contrast behind the alarm | `DFADetection`, `OnsetEstimate` |
| AR graph | `graph.py` | Correlation of per-channel AR(p) innovations | `GraphResult` |
| DFA graph | `graph.py` | Multiscale DFA exponents + detrended cross-correlation (DCCA-like) | `GraphResult` + `alpha`, `fluctuation` |
| Wavelet–Kuramoto graph | `graph.py` | Morlet wavelet phases, pairwise phase-locking value, circular-shift surrogate test, Kuramoto order parameter | `GraphResult` + surrogate thresholds, order parameter |
| Ensemble / auto | `graph.py` | Intersection of DFA and Kuramoto edges; `auto` picks AR for stationary baselines, ensemble otherwise | `GraphResult` |
| Source ranking | `localization.py` | Scores peak, energy, latency and neighbor agreement; softmax weights | `SourceRanking` |
| GNN / GAT | `learning.py` | Pure-NumPy supervised node classifiers trained on labelled episodes | `GraphProcessPrediction` |
| Agent team | `agents.py` | Role-based LLM reviewers + coordinator over bounded JSON evidence | `AgentReport` |
| Episode labelling | `labeling.py` | Finds every declustered EVT event per recording, builds node features on the frozen baseline graph, labels sources as manual / pseudo / abstained | `EpisodeLabels` |
| Training | `training.py` | Group-wise split, GNN/GAT training with per-epoch history, Top-1/Top-k/MRR/NLL vs. heuristic, `best_epoch` | `TrainingReport` |
| Evaluation orchestration | `evaluation.py` | Routes each 1-D/n-D case, scores detection (hit/miss/false alarm/delay), n-D localization and, with an `onset` config, the onset error, alarm delay and per-rule early/false-alarm rates | `EvaluationReport` |
| Progress | `progress.py` | `verbose` progress bars (tqdm or text) and `progress_callback` events | `ProgressEvent` |
| Visualization | `visualization.py` | Detection, labelled recordings, training dashboard, attention, evaluation plots (matplotlib) | `Figure` |
| Synthetic data | `synthetic.py` | Reproducible 1-D/n-D episodes and multi-event recordings with known source; fractional Gaussian noise and Hurst-burst 1-D episodes | `SyntheticEpisode` |

### EVT detection ("when?")

1. Channel-wise robust z-scores: `|x − median| / (1.4826·MAD)` using the
   baseline only.
2. Per time step, the mean of the `top_k` largest z-scores becomes a scalar
   indicator (so one noisy channel cannot trigger an alarm alone when
   `top_k > 1`).
3. Peaks over the baseline `tail_quantile` are fitted with a generalized Pareto
   distribution; the alarm threshold is the level with exceedance probability
   `1 − alarm_probability`. If too few excesses exist, an empirical quantile is
   used.
4. The event time is the first post-baseline index that starts `persistence`
   consecutive exceedances.

Everything is fit on the baseline, so test/event data cannot leak into the
threshold.

#### One channel: DFA detection and onset refinement (opt-in)

On one channel amplitude EVT reports a run start that lags a slowly growing
event, and misses events that change the *texture* (scaling) of the signal more
than its amplitude. `GraphEVTPipeline(evt, onset=DFAOnsetConfig())` adds:

* a causal DFA indicator (AR-whitened rolling DFA in a trailing window, robust
  z-score against the baseline, bootstrap POT/GPD threshold);
* a `rule` combining it with the amplitude alarm (`"either"` splits the
  false-alarm budget with a Šidák correction);
* `refine_onset`, which searches the onset behind the alarm from the
  after-minus-before contrast of the DFA statistic and falls back to
  `τ_r − r + 1` when the contrast is not significant.

```python
from graph_evt_agent import DFAOnsetConfig, EVTConfig, GraphEVTPipeline
run = GraphEVTPipeline(EVTConfig(400, top_k=1), onset=DFAOnsetConfig()).run_detailed(series)
run.detection        # unchanged amplitude EVT
run.onset            # alarm_time, decision_time, onset_time, accepted, method
run.onset.detection  # DFADetection: both indicators, thresholds and alarm times
```

Detection is causal; refinement looks at most `window` samples past the alarm.
With `onset=None` (default) and on the n-D route outputs are bitwise identical
to v0.1.0. The benchmark in `docs/benchmarks/dfa_onset.md` shows where DFA helps
and where a simple energy CUSUM is as good.

### Graph construction ("where could it spread?")

The graph always uses **only the baseline** and is undirected with self-loops.
Edges are association hypotheses, not causal links.

- **AR (`method="ar"`)** – fits a separate AR(`ar_order`) model to each channel
  and connects channels whose residuals correlate above `edge_threshold`.
  Suitable for roughly stationary signals.
- **DFA (`method="dfa"`)** – integrates each channel, removes local linear
  trends in windows of each `dfa_scales` size, estimates the Hurst-like
  exponent α per channel, and combines (50/50) the mean detrended
  cross-correlation with the similarity of α. Robust to slow trends and
  non-stationarity. Diagnostics: `graph.diagnostics["alpha"]`,
  `["fluctuation"]`, `["scales"]`.
- **Wavelet + Kuramoto (`method="kuramoto"`)** – convolves each channel with a
  complex Morlet wavelet at every period in `wavelet_periods`, extracts phases,
  and computes pairwise phase-locking values (PLV). An edge requires PLV ≥
  `edge_threshold` **and** PLV above the `surrogate_quantile` of
  `surrogate_count` circular-shift surrogates (reproducible via
  `random_state`). The mean Kuramoto order parameter per band is in
  `graph.diagnostics["order_parameter_mean"]`. Good for oscillatory,
  synchronizing systems (EEG, power grids, coupled oscillators).
- **Ensemble (`method="ensemble"`)** – keeps only edges accepted by both DFA and
  Kuramoto (conservative); dependence is their geometric mean.
- **Auto (`method="auto"`, default)** – AR if a four-block mean/variance check
  calls the baseline stationary, otherwise ensemble. For experiments, fix the
  method on training data instead.

Opt-in dependence measures (the defaults above are unchanged):

- **Correlation (`method="corr"`)** – |corr| of the channels at lag 0.
- **Partial correlation (`method="partial"`)** – |partial corr| from the inverse
  correlation matrix; removes what the other channels explain at lag 0, so a
  chain `a – b – c` does not produce an `a – c` edge.
- **Lagged cross-correlation (`method="xcorr"`)** – best corr(x_i(t), x_j(t + lag))
  over |lag| ≤ `max_lag`; for delayed propagation. The lag of every pair is in
  `graph.diagnostics["lag"]`.
- **Prewhitened (`method="pwxcorr"`)** – the same on AR(`ar_order`) innovations
  (Box–Jenkins prewhitening): sharper peaks for smooth, autocorrelated channels.
- **Conditional Granger (`method="granger"`)** – for each target channel, a ridge
  regression (`ridge`) on lags `lag_step, 2·lag_step, …, max_lag` of all channels;
  the strength of `i → m` is ln(RSS without `i` / RSS with all). A two-step path
  `i → j → m` is explained by `j`, so only direct links stay strong. The graph uses
  max(G[i, m], G[m, i]); the directed strengths are in
  `graph.diagnostics["directed_strength"]`. Predictive, not causal.

Edge rules and checks for these methods:

- `edge_rule="threshold"` (default, dependence ≥ `edge_threshold`) or
  `edge_rule="topk"` (the `top_k_edges` strongest partners of every node, union);
  `topk` also works for `ar` and `dfa`.
- `prune_indirect=True` (`xcorr`, `pwxcorr`) removes `i – j` when a node `k` gives
  stronger `i – k` and `k – j` links with |lag_ik| + |lag_kj| within
  `lag_tolerance` of |lag_ij|.
- `surrogate_test=True` (`corr`, `xcorr`, `pwxcorr`) keeps an edge only above the
  `surrogate_quantile` of `surrogate_count` independent circular channel shifts.

On a delayed 5-node network (`tests/test_graph_methods.py`) conditional Granger
recovers the edges exactly, lagged correlation adds indirect pairs, and lag-0
measures miss the delayed links; partial correlation recovers a Gaussian chain
that plain correlation over-connects.

You can call the builders directly without detection:

```python
from graph_evt_agent import GraphConfig
from graph_evt_agent.graph import build_graph, dfa_graph, kuramoto_wavelet_graph

g = build_graph(baseline_array, GraphConfig(method="kuramoto", wavelet_periods=(8.0, 16.0)))
print(g.method, g.adjacency.astype(int), g.diagnostics["order_parameter_mean"])

g = build_graph(baseline_array, GraphConfig(method="granger", max_lag=40, lag_step=5,
                                            edge_rule="topk", top_k_edges=2))
print(g.method, g.adjacency.astype(int), g.diagnostics["directed_strength"].round(3))
```

### Source ranking ("which node first?")

For a window of 12 samples after the alarm, each channel gets features
`[peak, energy, latency, degree, neighbor_peak]`. The score
`peak + √energy + 0.15·neighbor_peak − 0.5·latency` is turned into softmax
weights. This is a transparent, untrained baseline; weights are relative
scores, not calibrated probabilities. Univariate input is never localized.

### GNN and GAT (learned localization)

`GraphProcessModel` trains two compact models in pure NumPy (Adam, L2,
node-level cross-entropy) from `GraphEpisode(features, adjacency, source)`
objects:

- **GNN** – each node sees its own features plus normalized 1-hop and 2-hop
  neighborhood aggregates, followed by a tanh hidden layer and a per-node logit.
- **GAT** – learns source/target attention vectors with LeakyReLU, masked to
  baseline edges, and classifies from self + attention-weighted neighbor
  features. The returned `attention` matrix `[i, j]` is a directed,
  episode-specific "process graph" (how much node *i* relies on neighbor *j*).

It needs **independent episodes with known source labels**; the package never
invents pseudo-labels. When a fitted model is passed to the pipeline via
`process_model=`, results appear in `run.process`.

For **1-D recordings**, the physical source sensor is not identifiable, but a
temporal graph can learn the event-onset window. `univariate_temporal_graph`
turns overlapping windows into nodes, connects neighboring windows, and uses
a clean prefix for robust feature scaling. The convenience trainer uses the
same GNN, GAT, split logic, metrics, and model persistence as the n-D path:

```python
from graph_evt_agent import GraphLearningConfig, ProcessModelTrainer, TemporalGraphConfig

temporal = TemporalGraphConfig(window_size=32, stride=8, baseline_size=400)
report = ProcessModelTrainer(
    GraphLearningConfig(epochs=300), validation_fraction=0.25
).train_1d(
    {"run-a": signal_a, "run-b": signal_b, "run-c": signal_c},
    {"run-a": 710, "run-b": 843, "run-c": 692},
    temporal_config=temporal,
)
```

Here the prediction is a **time-window index**, rather than a channel index.
Build a graph for a new recording with `univariate_temporal_graph`, call
`report.model.predict(features, adjacency)`, and map the predicted node through
the returned `window_starts`. Keep the configured baseline prefix event-free
and split independent recordings (not windows from one recording) across
training and validation.

#### Weighted, fully connected temporal graphs and pruning

By default (`edge_method="neighborhood"`) each window is only linked to its
nearest windows. Set `edge_method` to link **every pair of windows** with a
similarity weight in `[0, 1]`:

| `edge_method` | Edge weight between windows *i* and *j* |
|---|---|
| `"dfa"` | Cross-DFA: ½·mean \|detrended cross-correlation\| over `dfa_scales` + ½·exp(−\|α<sub>i</sub> − α<sub>j</sub>\|) of the per-window DFA exponents (default scales: powers of two from 4 to `window_size/2`, so `window_size ≥ 16`). |
| `"wavelet"` | Periodized orthonormal DWT (`wavelet="haar" \| "db2" \| "db4"`, `wavelet_levels`): (1 − Jensen–Shannon distance of the relative level energies) × √(min/max total energy). |
| `"ar"` | \|Pearson correlation\| of the windows' one-step innovations under one AR(`ar_order`) model fitted on the baseline prefix only. |

The dense graph can then be sparsified with `prune`, keeping the weights of
the retained edges:

| `prune` | Kept edges |
|---|---|
| `"none"` | all (fully connected) |
| `"threshold"` | weight ≥ `prune_threshold` |
| `"knn"` | each node's `prune_k` strongest edges (symmetric union) |
| `"mst"` | maximum spanning tree ∪ `prune_k` strongest per node — always connected |
| `"disparity"` | disparity-filter backbone at significance `prune_alpha` (Serrano et al., 2009) |

`prune_connected=True` adds the maximum spanning tree to any result so no
window is isolated; use it with `"disparity"` or a high threshold, which on a
near-uniform dense graph otherwise remove almost every edge.

```python
from graph_evt_agent import TemporalGraphConfig, build_temporal_graph
from graph_evt_agent.visualization import plot_temporal_graph

temporal = TemporalGraphConfig(window_size=16, stride=8, baseline_size=400,
                               edge_method="wavelet", prune="mst", prune_k=2)
graph = build_temporal_graph(signal, temporal)
graph.full_weights   # dense [node, node] weights before pruning
graph.adjacency      # pruned weights (0 = no edge, unit diagonal)
graph.density        # fraction of window pairs still linked
plot_temporal_graph(signal, graph, event_time=710)
report = ProcessModelTrainer().train_1d(recordings, onsets, temporal_config=temporal)
```

The five node features keep their schema (`TEMPORAL_FEATURE_NAMES`), but on a
weighted graph `degree` is the node strength (sum of edge weights) and
`neighbor` is the weight-averaged peak. `GraphProcessModel` accepts weighted
adjacency everywhere: the GNN aggregates with row-normalized weights and the
GAT adds `log(weight)` to its attention logits; boolean graphs behave exactly
as before. As with the baseline graph method, choose `edge_method` and
`prune` on training/validation recordings, never on the test set.

#### Onset context features: finding where an event *starts*

Edges (`edge_method`) say which windows *look alike*; they do not say where
the signal changed. An onset is a change point, and a slowly growing event
(e.g. an exponential taper) stays below the noise for tens of samples, so the
onset window itself looks like background while the GNN's receptive field
(two hops × `stride`) is too short to see the later growth. The five base
features and the heuristic therefore pick the *peak*, not the *onset*.

`context=(...)` appends, for each horizon `H` in `context_horizons`, the level
of the next `H` samples and its contrast with the previous `H` samples,
computed on innovations of an AR(`ar_order`) model fitted on the baseline
only (so oscillations are whitened away):

| `context` | Columns per horizon |
|---|---|
| `"ar"` | log innovation energy after the window start; after − before |
| `"wavelet"` | Jensen–Shannon distance of the DWT level spectrum from the baseline; after − before |
| `"dfa"` | DFA exponent minus the baseline exponent; after − before |

```python
temporal = TemporalGraphConfig(window_size=32, stride=8, baseline_size=300, ar_order=8,
                               context=("ar", "wavelet", "dfa"),
                               context_horizons=(32, 64, 128))
temporal.feature_names   # 5 base + 18 context column names
```

With several horizons the model learns the (consistent) delay between the
true onset and the first visible growth. On `generate_additive_fractal_series`
recordings with randomised onsets (48 training / 40 test recordings), the
predicted window centre was within ±16 samples of the onset for 100 % of test
recordings with `context=("ar",)`, versus ≈ 25 % without context;
`"wavelet"` alone reached ≈ 55 % and `"dfa"` alone gave no gain, because
spectral shape and scaling change only once the event exceeds the noise.
Context looks `max(context_horizons)` samples ahead: it is meant for
retrospective labelling, and an online detector must wait that long. Train on
recordings with **different** onset positions, otherwise the model can learn
the position instead of the dynamics. The heuristic ranker ignores the extra
columns.

### Orchestration and agents

There are two orchestration layers:

1. **Numerical orchestrator (`PipelinePlanner`)** – deterministic. It plans the
   eligible actions (`inspect_input`, `check_stationarity`, `detect_evt`,
   `detect_dfa` and `refine_onset` on the 1-D route with an `onset` config,
   `build_baseline_graph`, `rank_source`, `infer_gnn_gat_process`), then
   records what actually ran and a `stop_reason`
   (`no_evt_detected`, `single_channel_cannot_localize`, or `None`). Inspect it
   at `run.plan`.
2. **LLM review team (`EVTAgentTeam`)** – runs the pipeline, builds a bounded
   JSON evidence summary (no raw samples), and calls reviewer roles in a fixed
   order: input reviewer → EVT reviewer → graph reviewer → localization
   reviewer → coordinator. Graph and localization reviewers are skipped for
   univariate or undetected cases, so a run costs 5 or 3 LLM calls. Every role
   is instructed not to change numbers and to separate statistical rarity from
   causality.

`MistralClient` wraps the official `mistralai` SDK, reads `MISTRAL_API_KEY` from
the environment, retries 429/5xx/connection errors, and raises a sanitized
`MistralAPIError` for 401/403. Any object with
`complete(system: str, user: str) -> str` can replace it (another LLM provider,
a local model, or a fake for tests).

## How to use it

For a step-by-step story (labelling → training with quality plots → 1-D/n-D
evaluation → progress callbacks) with executed notebooks, see
[STORY.md](STORY.md) and [`notebooks/`](../notebooks).

### Install

```bash
git clone https://github.com/D2718281828nis/Graph-EVT-agent.git
cd Graph-EVT-agent
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .          # core: numpy, scipy, mistralai
python -m pip install -e '.[edf]'   # + EDF/BDF reading
python -m pip install -e '.[dev]'   # + pytest, ruff
pytest                              # offline tests, no API key needed
```

Requires Python ≥ 3.10.

### Prepare data

- Shape `[time, channel]`, synchronous samples, at least one signal channel.
- The first `baseline_size` samples (≥ 20, and enough for the largest DFA
  scale ×2) must be pre-event background, followed by at least one more sample.
- CSV must be **wide** (`timestamp,A1,A2,...`), with a unique header, numeric
  values, strictly increasing time. Long format must be pivoted first.
- EDF channels must share sampling frequency and length (no hidden resampling).
- Missing values raise an error unless you choose
  `InputConfig(missing="drop_rows" | "interpolate")`.

### 1. Numerical pipeline (no LLM, no network)

```python
from graph_evt_agent import EVTConfig, GraphConfig, GraphEVTPipeline, load_timeseries

pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=5_000, tail_quantile=0.95,
              alarm_probability=0.999, top_k=3, persistence=5),
    GraphConfig(method="ensemble", edge_threshold=0.4,
                dfa_scales=(8, 16, 32, 64), wavelet_periods=(8.0, 16.0, 32.0),
                surrogate_count=199, random_state=42),
)
run = pipeline.run_detailed("episode.csv")   # or a .edf/.bdf path, array, DataFrame

print(run.input_profile.channel_names)
print(run.plan.completed_actions, run.plan.stop_reason)
print("event at", run.detection.time_index, "threshold", run.detection.alarm_threshold)
if run.ranking is not None:
    names = run.input_profile.channel_names
    for node, w in zip(run.ranking.node_ids, run.ranking.probabilities):
        print(names[node], round(float(w), 3))
```

`pipeline.run(...)` returns the older `(detection, graph, ranking)` tuple.

In-memory data works too:

```python
from graph_evt_agent import TimeSeriesInput
run = pipeline.run_detailed(TimeSeriesInput(values=X, timestamps=t, channel_names=("A1", "A2", "A3")))
run = pipeline.run_detailed({"A1": a1, "A2": a2})      # dict of channels
run = pipeline.run_detailed(df)                          # pandas DataFrame
```

### 2. Train and use the GNN/GAT

```python
from graph_evt_agent import GraphEpisode, GraphLearningConfig, GraphProcessModel

episodes = []
for series, known_source in labelled_training_episodes:     # your labelled data
    r = pipeline.run_detailed(series)
    if r.ranking is not None:
        episodes.append(GraphEpisode(r.ranking.features, r.graph.adjacency, known_source))

model = GraphProcessModel(GraphLearningConfig(hidden_dim=8, epochs=300, random_state=42)).fit(episodes)

learned = GraphEVTPipeline(pipeline.evt_config, pipeline.graph_config, process_model=model)
res = learned.run_detailed(new_series)
print(res.ranking.source, res.process.gnn_source, res.process.gat_source)
print(res.process.attention)   # episode-specific directed attention graph
```

All episodes must have the same channel count/order and feature schema.
Evaluate on held-out subjects/devices against the transparent ranker before
trusting the learned model.

### 3. Add the LLM reviewer team

```bash
read -s MISTRAL_API_KEY && export MISTRAL_API_KEY   # never hard-code the key
```

```python
from graph_evt_agent.agents import EVTAgentTeam, MistralClient, MistralAPIError

team = EVTAgentTeam(pipeline=pipeline, client=MistralClient(model="mistral-small-latest"))
try:
    report = team.run("episode.csv", task="Find the probable first contact of the episode")
    print(report.final_report)
    print(report.graph_review)
    numbers = report.result           # full JSON-safe numeric result
except MistralAPIError as err:
    print(err)                        # keep pipeline.run_detailed() output as fallback
```

Prompts are currently written in Russian, so reviews usually come back in
Russian; the `task` text can be in any language.

Use another provider by implementing one method:

```python
class MyClient:
    def complete(self, system: str, user: str) -> str:
        return my_llm.chat(system=system, user=user)

team = EVTAgentTeam(pipeline, MyClient())
```

In GitHub Actions, store the key as the `MISTRAL_API_KEY` repository secret and
pass it only to the step that needs it.

## Typical use cases

- **EEG/iEEG/MEG**: detect a seizure-like or interictal extreme and rank
  candidate onset electrodes; Kuramoto/wavelet graphs capture band-limited
  synchrony.
- **Industrial sensor networks / SCADA**: find when a multi-sensor fault began
  and which sensor deviated first; DFA handles drifting baselines.
- **Power grids and coupled oscillators**: phase-locking graph and order
  parameter describe synchronization before a disturbance.
- **Research benchmarking**: a leakage-safe, reproducible baseline to compare
  against learned localizers (GNN/GAT, MLP, GCN, shuffled-graph controls).

## Limits to keep in mind

- Rare ≠ pathological; a graph edge ≠ causation; first-to-deviate ≠ physical
  source.
- POT assumes roughly independent exceedances; check tail fit and consider
  declustering for strongly autocorrelated data. The rolling DFA indicator is
  strongly autocorrelated by construction, so its false-alarm rate must be
  measured (see `docs/benchmarks/dfa_onset.md`), not taken from the ARL₀ formula.
- At small scales DFA `log F(s)` is close to a detrended variance; benchmark it
  against a plain energy/variance detector before claiming a texture effect.
  DFA refinement uses up to `window` samples after the alarm and drifts early
  on pulses shorter than the window.
- Choose `top_k`, thresholds, graph method, DFA scales and wavelet periods on
  training data, then freeze them.
- Ranking weights are uncalibrated; the GNN/GAT needs many independent labelled
  episodes and gains must be demonstrated on held-out data.
- Directed graphs, automatic AR order selection, resampling and long-format
  CSV are not supported.
- LLM reviews are unverified natural language; if any LLM call fails,
  `EVTAgentTeam.run` raises (no partial report).
- Not a medical or industrial decision system on its own.
