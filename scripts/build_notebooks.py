"""Build the tutorial notebooks in notebooks/.

Usage: python scripts/build_notebooks.py [--execute] [--only 05]
With --execute (needs nbclient and ipykernel) outputs are stored, so the
notebooks render on GitHub. --only PREFIX builds just the notebooks whose
file name starts with PREFIX (the others keep their stored outputs).
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1] / "notebooks"
ROOT.mkdir(exist_ok=True)
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

SETUP = """\
# If the package is not installed yet (run once, then restart the kernel):
# %pip install "graph-evt-agent[notebooks] @ git+https://github.com/D2718281828nis/Graph-EVT-agent"
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42"""

notebooks = {}

notebooks["01_quickstart_1d_nd.ipynb"] = [
    md("""# 1. Quick start: one call for 1-D and n-D series

This notebook shows the smallest useful integration of **Graph-EVT-agent** into your
own code. You push a time series into `GraphEVTPipeline.run_detailed`; the deterministic
planner decides the route:

* **1-D** (one channel) → input check → EVT detection → stop (a single channel cannot be localized);
* **n-D** (several channels) → input check → EVT detection → baseline graph → source ranking.

We use the package's synthetic generators so every number is reproducible and the true
onset and source are known. Replace them with `load_timeseries("your.csv")` for real data."""),
    code(SETUP),
    code("""from graph_evt_agent import EVTConfig, GraphConfig, GraphEVTPipeline, TimeSeriesInput
from graph_evt_agent.synthetic import make_propagation_episode, make_univariate_episode
from graph_evt_agent import visualization as viz

multichannel = make_propagation_episode(n_channels=6, source=2, baseline_size=400, seed=SEED)
univariate = make_univariate_episode(baseline_size=400, seed=SEED)
print("n-D:", multichannel.values.shape, "true onset", multichannel.event_time,
      "true source", multichannel.channel_names[multichannel.source])
print("1-D:", univariate.values.shape, "true onset", univariate.event_time)"""),
    md("""## Configure once, reuse everywhere

`baseline_size` samples at the start **must** be pre-event background: robust scaling,
the POT/GPD threshold and the channel graph are all frozen on it. `verbose=True` draws a
progress bar (tqdm if installed, otherwise a plain text bar) so you can see which stage runs."""),
    code("""pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=400, tail_quantile=0.95, alarm_probability=0.999,
              top_k=3, persistence=3),
    GraphConfig(method="ar", edge_threshold=0.2, random_state=SEED),
    verbose=True,
)
nd = pipeline.run_detailed(multichannel.as_input())   # values + channel names
od = pipeline.run_detailed(univariate.values[:, 0])"""),
    md("## Inspect the route the planner took"),
    code("""pd.DataFrame([
    {"input": "n-D", "route": nd.plan.route, "detected": nd.detection.detected,
     "alarm index": nd.detection.time_index, "stop reason": nd.plan.stop_reason,
     "completed actions": " → ".join(nd.plan.completed_actions),
     "top source": nd.input_profile.channel_names[nd.ranking.source]},
    {"input": "1-D", "route": od.plan.route, "detected": od.detection.detected,
     "alarm index": od.detection.time_index, "stop reason": od.plan.stop_reason,
     "completed actions": " → ".join(od.plan.completed_actions), "top source": None},
])"""),
    md("""## Visualize detection and ranking

The upper panel shows the robust top-k indicator against the POT/GPD threshold fitted on the
baseline; the lower panel (n-D only) shows the transparent source ranking. Weights are relative
scores, not calibrated probabilities of physical causation."""),
    code("fig = viz.plot_detection(nd)"),
    code("fig = viz.plot_detection(od)"),
    md("""## Your own data

```python
from graph_evt_agent import load_timeseries
source = load_timeseries("episode.csv")            # wide CSV: timestamp,A1,A2,...
source = load_timeseries("record.edf")             # needs the [edf] extra
result = pipeline.run_detailed(source, verbose=False)
```

A pandas `DataFrame`, a `dict[str, array]` or a NumPy `[time, channel]` array work as well.
Continue with **02_label_episodes.ipynb** to turn long recordings into labelled episodes."""),
    md("""## Since 0.3.0: the same run as a frozen procedure

`GraphEVTPipeline` is one preset of a general procedure. `ProcedureAgent` runs any plan of registered tools
(wavelets, DFA, Kuramoto synchrony, EVT thresholds, run rules, "where" measures …), hashes the plan before it reads
the data and keeps a trace of every tool call. The legacy preset wraps this notebook's pipeline and gives the
same numbers; notebook **06** builds a plan from the tools, and **07–09** run the three worked examples."""),
    code("""from graph_evt_agent import ProcedureAgent, ProcedureSpec

agent = ProcedureAgent(ProcedureSpec.legacy_v02(pipeline.evt_config, pipeline.graph_config))
run = agent.run({"values": multichannel.values})
legacy = run.outputs["run"]
print("spec hash:", run.spec_hash[:16], "| same alarm as above:",
      legacy.detection.time_index == nd.detection.time_index)
print([call.name for call in run.trace])"""),
]

notebooks["02_label_episodes.ipynb"] = [
    md("""# 2. Labelling episodes with EVT and the channel graph

A GNN/GAT needs many **independent labelled episodes**. `EpisodeLabeler` builds them from long
recordings:

1. freeze robust scaling, the POT/GPD threshold and the channel graph on each recording's baseline;
2. find *every* persistent alarm (declustered with a refractory period), not only the first;
3. compute node features `[peak, energy, latency, degree, neighbor_peak]` for every event;
4. assign a label origin:
   * `manual` – an expert annotation `(event_time, source)` matches the detected onset;
   * `pseudo` – no annotation, but the transparent ranker is confident (weight and margin thresholds);
   * `abstained` – ambiguous, kept for inspection but not used for training.

> Pseudo-labels copy the transparent ranker. They are useful for bootstrapping, but a model
> trained only on them imitates the ranker. Always evaluate against manual labels."""),
    code(SETUP),
    code("""from graph_evt_agent import (EVTConfig, GraphConfig, GraphEVTPipeline,
                             EpisodeLabeler, LabelingConfig)
from graph_evt_agent.synthetic import make_recording
from graph_evt_agent import visualization as viz

# 12 recordings with 10 events each. gain_jitter makes some neighbors respond louder
# than the true source, so "largest peak" is not always right – like real sensors.
recordings = {f"rec{i:02d}": make_recording(n_events=10, n_channels=6, baseline_size=400,
                                            amplitude=8, gain_jitter=0.8, delay_per_hop=3,
                                            seed=SEED + i)
              for i in range(12)}
pipeline = GraphEVTPipeline(EVTConfig(baseline_size=400, persistence=3),
                            GraphConfig(method="ar", edge_threshold=0.2, random_state=SEED))
labeler = EpisodeLabeler(pipeline, LabelingConfig(min_confidence=0.5, min_margin=0.2,
                                                  refractory=50), verbose=True)"""),
    md("## Pseudo-labels only (no annotations)"),
    code("""pseudo = labeler.label({key: rec.as_input() for key, rec in recordings.items()})
print(pseudo.summary())
table = pd.DataFrame(pseudo.to_records())
table.head(8)"""),
    code("""fig = viz.plot_labelled_recording(recordings["rec00"].values, pseudo, "rec00",
                                  channel_names=recordings["rec00"].channel_names,
                                  baseline_size=400)"""),
    md("""## How good are the pseudo-labels?

Because the data are synthetic we know the truth, so we can measure what you usually cannot:
how often the confident heuristic label is correct."""),
    code("""def true_source(series_id, event_time):
    rec = recordings[series_id]
    nearest = int(np.argmin([abs(onset - event_time) for onset in rec.event_times]))
    return rec.sources[nearest]

table["true_source"] = [true_source(s, t) for s, t in zip(table.series_id, table.event_time)]
labelled = table[table.origin == "pseudo"]
print(f"pseudo-label accuracy: {(labelled.source == labelled.true_source).mean():.2f} "
      f"on {len(labelled)} episodes; abstained: {(table.origin == 'abstained').sum()}")"""),
    md("""## Adding expert annotations

Annotations are `(event_time, source)` pairs per recording; `source` may be a channel index or
name. A detected onset within `match_tolerance` samples inherits the manual label. Here we
annotate every event with the ground truth, as an expert would after review."""),
    code("""annotations = {key: list(zip(rec.event_times, rec.sources)) for key, rec in recordings.items()}
manual = labeler.label({key: rec.as_input() for key, rec in recordings.items()}, annotations)
print(manual.summary())
# Save for the next notebook / other programs
pd.DataFrame(manual.to_records()).to_csv("labelled_episodes.csv", index=False)"""),
    md("""In practice you would annotate only part of the recordings, train on
`origins=("manual", "pseudo")`, and keep manually labelled recordings for validation.
Continue with **03_train_gnn_gat.ipynb**."""),
]

notebooks["03_train_gnn_gat.ipynb"] = [
    md("""# 3. Training the GNN and GAT process model and visualizing its quality

`ProcessModelTrainer` fits `GraphProcessModel` on labelled episodes:

* the **GNN** uses each node's features plus 1-hop and 2-hop neighborhood aggregates;
* the **GAT** learns attention restricted to baseline graph edges and returns a per-episode
  directed attention matrix;
* validation holds out **whole recordings**, so events from one recording never appear in both
  train and validation;
* every epoch records loss and top-1 accuracy for train and validation, and final metrics are
  compared with the untrained transparent ranker (Top-1, Top-3, MRR, NLL)."""),
    code(SETUP),
    code("""from graph_evt_agent import (EVTConfig, GraphConfig, GraphEVTPipeline, EpisodeLabeler,
                             GraphLearningConfig, GraphProcessModel, ProcessModelTrainer,
                             TimeSeriesInput)
from graph_evt_agent.synthetic import make_recording
from graph_evt_agent import visualization as viz

recordings = {f"rec{i:02d}": make_recording(n_events=10, n_channels=6, baseline_size=400,
                                            amplitude=8, gain_jitter=0.8, delay_per_hop=3,
                                            seed=SEED + i)
              for i in range(12)}
annotations = {key: list(zip(rec.event_times, rec.sources)) for key, rec in recordings.items()}
pipeline = GraphEVTPipeline(EVTConfig(baseline_size=400, persistence=3),
                            GraphConfig(method="ar", edge_threshold=0.2, random_state=SEED))
labeler = EpisodeLabeler(pipeline)
values = {key: rec.as_input() for key, rec in recordings.items()}
manual = labeler.label(values, annotations)
pseudo = labeler.label(values)
print("manual:", manual.summary())
print("pseudo:", pseudo.summary())"""),
    md("## Train on manual labels (with a progress bar)"),
    code("""trainer = ProcessModelTrainer(
    GraphLearningConfig(hidden_dim=8, epochs=300, learning_rate=0.02, random_state=SEED),
    validation_fraction=0.25, random_state=SEED, verbose=True,
)
report = trainer.train(manual)
pd.DataFrame(report.summary_table()).round(3)"""),
    md("""## Training-quality dashboard

* **Learning curves** – solid = train, dashed = validation. A validation loss that rises while the
  training loss keeps falling means overfitting: reduce `epochs`/`hidden_dim` or add episodes.
* **Model comparison** – learned models are only worth using if they beat the transparent ranker
  on validation.
* **Confusion matrices** – which true sources get confused with which (usually graph neighbors)."""),
    code("fig = viz.plot_training_report(report, channel_names=recordings['rec00'].channel_names)"),
    md("""## Early stopping from the learning curves

The dotted line marks `report.best_epoch`, the epoch with the lowest validation loss. Retraining
with that many epochs is a simple early-stopping rule. Strictly, choosing it on the validation
set makes validation optimistic – confirm the final choice on an untouched test set
(notebook 4)."""),
    code("""print("best epoch:", report.best_epoch)
early = ProcessModelTrainer(
    GraphLearningConfig(hidden_dim=8, epochs=report.best_epoch, random_state=SEED),
    validation_fraction=0.25, random_state=SEED).train(manual)
pd.DataFrame(early.summary_table()).query("split == 'validation'").round(3)"""),
    code("fig = viz.plot_training_history(early)"),
    md("""## Pseudo-labels: the teacher ceiling

Training on pseudo-labels and validating on **manual** labels shows the limitation stated in
notebook 2: the student learns to imitate the heuristic, so it cannot be expected to beat it."""),
    code("""pseudo_train = [e for e in pseudo.select() if e.series_id in {"rec00", "rec01", "rec02", "rec03",
                                                              "rec04", "rec05", "rec06", "rec07"}]
manual_val = [e.to_graph_episode() for e in manual.select()
              if e.series_id in {"rec08", "rec09", "rec10", "rec11"}]
pseudo_report = ProcessModelTrainer(GraphLearningConfig(epochs=300, random_state=SEED)).train(
    [e.to_graph_episode() for e in pseudo_train], validation=manual_val)
pd.DataFrame(pseudo_report.summary_table()).query("split == 'validation'").round(3)"""),
    code("fig = viz.plot_training_history(pseudo_report)"),
    md("## Use, inspect and save the trained model"),
    code("""trained = GraphEVTPipeline(pipeline.evt_config, pipeline.graph_config, process_model=early.model)
episode = recordings["rec11"]
result = trained.run_detailed(TimeSeriesInput(episode.values[:700], channel_names=episode.channel_names))
names = episode.channel_names
print("true source:", names[episode.sources[0]],
      "| heuristic:", names[result.ranking.source],
      "| GNN:", names[result.process.gnn_source],
      "| GAT:", names[result.process.gat_source])
fig = viz.plot_attention(result.process, names)"""),
    code("""early.model.save("graph_process_model.npz")
restored = GraphProcessModel.load("graph_process_model.npz")
np.allclose(restored.predict(result.ranking.features, result.graph.adjacency).gat_probabilities,
            result.process.gat_probabilities)"""),
    md("""Attention is a learned predictive weight, **not** proof of physical direction or causation.
Continue with **04_evaluation_orchestration.ipynb**."""),
]

notebooks["04_evaluation_orchestration.ipynb"] = [
    md("""# 4. Evaluation orchestration for mixed 1-D and n-D inputs

`EvaluationOrchestrator` accepts any mix of inputs. For each case it runs the frozen pipeline,
reads the planner's route and scores only what that route supports:

| Route | Detection metrics | Localization metrics |
| --- | --- | --- |
| 1-D | hit / miss / early alarm / false alarm / correct rejection, delay | – (not identifiable) |
| n-D | same | rank of the true source for heuristic, GNN and GAT → Top-1, Top-3, MRR |

Cases without ground truth are still run and reported as `unlabelled`."""),
    code(SETUP),
    code("""from graph_evt_agent import (EVTConfig, GraphConfig, GraphEVTPipeline, EpisodeLabeler,
                             EvaluationCase, EvaluationOrchestrator, GraphLearningConfig,
                             ProcessModelTrainer)
from graph_evt_agent.synthetic import (make_propagation_episode, make_recording,
                                       make_univariate_episode)
from graph_evt_agent import visualization as viz

evt, graph = EVTConfig(baseline_size=400, persistence=3), GraphConfig(method="ar", edge_threshold=0.2)
# Train a process model on separate recordings (see notebook 3)
train_recordings = {f"rec{i}": make_recording(10, 6, amplitude=8, gain_jitter=0.8, seed=100 + i)
                    for i in range(10)}
labels = EpisodeLabeler(GraphEVTPipeline(evt, graph)).label(
    {k: r.as_input() for k, r in train_recordings.items()},
    {k: list(zip(r.event_times, r.sources)) for k, r in train_recordings.items()})
model = ProcessModelTrainer(GraphLearningConfig(epochs=80, random_state=SEED)).train(labels).model"""),
    md("## Push a mixed batch of test inputs"),
    code("""cases = []
for i in range(30):                                   # n-D with known source
    ep = make_propagation_episode(6, source=i % 6, amplitude=8, gain_jitter=0.8, seed=500 + i)
    cases.append(EvaluationCase.from_synthetic(ep, case_id=f"nd_{i}"))
for i in range(10):                                   # 1-D with an event
    cases.append(EvaluationCase.from_synthetic(make_univariate_episode(seed=600 + i), f"1d_event_{i}"))
for i in range(10):                                   # 1-D without an event
    ep = make_univariate_episode(seed=700 + i, amplitude=0)
    cases.append(EvaluationCase(ep.values[:, 0], event_time=None, case_id=f"1d_quiet_{i}"))
cases.append(make_propagation_episode(6, source=1, seed=900).values)  # raw input, no truth

orchestrator = EvaluationOrchestrator(
    GraphEVTPipeline(evt, graph, process_model=model), early_tolerance=0, k=3, verbose=True)
report = orchestrator.evaluate(cases)"""),
    code("pd.DataFrame(report.to_records()).head(10)"),
    code("pd.DataFrame(report.summary()).round(3)"),
    code("fig = viz.plot_evaluation(report)"),
    md("""## Embedding progress in another program

`verbose=2` also shows nested bars (each case's pipeline stages). For GUIs, services or logs,
pass a `progress_callback`; it receives `ProgressEvent(desc, step, total, message, elapsed)`."""),
    code("""import logging
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
log = logging.getLogger("my_app")

def on_progress(event):
    log.info("%s %d/%d (%.0f%%) %s", event.desc, event.step, event.total,
             100 * event.fraction, event.message)

quiet = EvaluationOrchestrator(GraphEVTPipeline(evt, graph), progress_callback=on_progress)
_ = quiet.evaluate(cases[:3])"""),
    md("""## Good practice

* Freeze every configuration (baseline length, tail quantile, graph method, labelling
  thresholds, model hyper-parameters) **before** the final evaluation.
* Split by subject/device/recording, never by samples of one episode.
* Report confidence intervals over independent episodes and compare against the heuristic
  and simple baselines. Synthetic scores here demonstrate behavior, not real-world accuracy."""),
]

notebooks["05_dfa_evt_1d.ipynb"] = [
    md("""# 5. One channel: EVT with DFA, and when the event really started

Amplitude EVT on one channel (`evt.detect`) has two blind spots:

* **late onset** – the persistence rule needs `r` exceedances in a row, so the run start
  τ_r − r + 1 lags the true onset t* when the event grows slowly;
* **texture changes** – an event that changes the *scaling* of the signal more than its
  amplitude is missed or caught late.

`DFAOnsetConfig` adds a causal DFA indicator to the 1-D route and refines the onset after an
alarm. This notebook walks through every step on a **Hurst burst** – a low-magnitude burst of
fractional Gaussian noise with H = 0.9 on a periodic background – and ends with a small
benchmark. The full benchmark is in `docs/benchmarks/dfa_onset.md`."""),
    code(SETUP),
    code("""from graph_evt_agent import (DFAOnsetConfig, EVTConfig, GraphEVTPipeline, detect_dfa,
                             energy_cusum_onset, refine_onset)
from graph_evt_agent.synthetic import make_hurst_burst_episode, make_univariate_episode

episode = make_hurst_burst_episode(baseline_size=400, magnitude=2.0, delta_hurst=0.4,
                                   background="periodic", seed=SEED)
x, t_star = episode.values[:, 0], episode.event_time
fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(x, lw=0.8)
ax.axvspan(0, 400, color="0.9", label="baseline (fitted, then frozen)")
ax.axvline(t_star, color="C3", ls="--", label="true onset t*")
ax.set(xlabel="sample", title="1-D series: Σ A_k sin(2πt/T_k + φ_k) + ε_t + 2σ Hurst burst (H = 0.9)")
ax.legend(loc="upper left");"""),
    md("""## 1. Rolling log F(s) and α

For every t the trailing window [t − w + 1, t] (w = 64) is whitened by an AR(8) model fitted
on the baseline (without it the sines push DFA to α ≈ 2 everywhere), integrated into a profile
and linearly detrended in boxes of s = 4, 8, 16. F(s) is the RMS residual; α is the slope of
log F against log s. Both only use samples ≤ t."""),
    code("""evt = EVTConfig(400, top_k=1, persistence=3)
config = DFAOnsetConfig()                      # scales (4, 8, 16), window 64, AR(8), rule "either"
detection = detect_dfa(x, evt, config)
rolling = detection.rolling

fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for i, s in enumerate(rolling.scales):
    axes[0].plot(rolling.log_fluctuation[:, i], lw=0.9, label=f"log F({s})")
axes[1].plot(rolling.alpha, color="k", lw=0.9, label="α (DFA slope)")
axes[1].axhline(0.5, color="0.5", ls=":", label="white noise α = 0.5")
for ax in axes:
    ax.axvline(t_star, color="C3", ls="--")
    ax.axvspan(0, 400, color="0.93")
    ax.legend(loc="upper left", ncol=4)
axes[1].set_xlabel("sample (window end)");"""),
    md("""## 2. The DFA indicator and its GPD threshold

D_t = |S_t − med_B S| / (1.4826 MAD_B S), with S_t = mean log F(s) and the median/MAD taken over
windows that lie fully inside the baseline. The POT/GPD threshold is fitted on independent
windows **resampled from the baseline AR innovations** (`calibration="bootstrap"`): the
overlapping baseline windows are so autocorrelated that a fit on them put the 0.999 threshold
far too low (≈3 % exceedances on event-free data). With rule `"either"` each detector runs at
γ^{1/2} (Šidák)."""),
    code("""fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
axes[0].plot(detection.amplitude_indicator, lw=0.8, label="amplitude indicator |z|")
axes[0].axhline(detection.amplitude_threshold, color="C1", label="amplitude q_EVT")
axes[1].plot(detection.dfa_indicator, lw=0.8, color="C2", label="DFA indicator D_t")
axes[1].axhline(detection.dfa_threshold, color="C1", label="DFA q_EVT (bootstrap POT/GPD)")
for ax in axes:
    ax.axvline(t_star, color="C3", ls="--")
    ax.axvspan(0, 400, color="0.93")
    ax.legend(loc="upper left")
print("per-detector γ:", detection.alarm_probabilities)"""),
    md("## 3. Amplitude alarm, DFA alarm and refined onset against t*"),
    code("""onset = refine_onset(x, detection, evt, config)
pd.DataFrame([
    {"estimate": "true onset t*", "sample": t_star},
    {"estimate": "amplitude run start τ_r − r + 1", "sample": detection.amplitude_time},
    {"estimate": "DFA run start", "sample": detection.dfa_time},
    {"estimate": "combined alarm (rule 'either')", "sample": detection.alarm_time},
    {"estimate": "alarm decided at τ_r", "sample": detection.decision_time},
    {"estimate": f"refined onset ({onset.method})", "sample": onset.onset_time},
]).assign(error=lambda d: d["sample"] - t_star)"""),
    md("""## 4. The contrast curve C(τ)

C(τ) = S̄[τ, τ+w) − S̄[τ−w, τ): the statistic of the w samples after τ minus that of the w
samples before, robust-standardised by baseline contrasts. The onset is the argmax over
τ ∈ [τ_r − L, τ_r − r + 1], accepted only above a POT/GPD threshold; otherwise the persistence
correction is kept. Refinement looks at most w samples past the alarm."""),
    code("""fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(onset.search_times, onset.contrast, color="C4", label="standardised contrast C̃(τ)")
ax.axhline(onset.threshold, color="C1", label="acceptance threshold")
ax.axvline(t_star, color="C3", ls="--", label="t*")
ax.axvline(onset.onset_time, color="C2", label=f"t̂ = {onset.onset_time}")
ax.axvline(detection.alarm_time, color="k", ls=":", label="run start")
ax.set(xlabel="τ", title="onset search behind the alarm")
ax.legend(loc="upper right");"""),
    md("""## 5. One call through the pipeline

The same thing from `GraphEVTPipeline`: the planner adds `detect_dfa` and `refine_onset` to the
1-D route; `result.detection` is the unchanged amplitude detection and `result.onset` the new
estimate. With `onset=None` (the default) the output is identical to v0.1.0."""),
    code("""result = GraphEVTPipeline(EVTConfig(400, top_k=1, persistence=3),
                          onset=DFAOnsetConfig()).run_detailed(x)
print(result.plan.completed_actions, result.plan.stop_reason)
print(result.detection.detected, result.detection.time_index)
print(result.onset)"""),
    md("""## 6. A small benchmark – including where DFA does not help

40 seeds per case (the full grid with 100 seeds per cell and tuned settings is in
`docs/benchmarks/dfa_onset.md`). Methods: (a) amplitude run start; (b) (a) + DFA refinement;
(c) (a) + Page CUSUM on AR-innovation energy (a plain variance competitor); (d) DFA alarm alone;
(e) rule "either" + DFA refinement. Detection counts alarms at or after t*; |error| is over
detected series."""),
    code("""cases = {
    "Hurst burst 2σ, ΔH=0.4, periodic": dict(make=make_hurst_burst_episode, magnitude=2.0,
                                             delta_hurst=0.4, background="periodic"),
    "variance burst 2σ, ΔH=0, white": dict(make=make_hurst_burst_episode, magnitude=2.0,
                                           delta_hurst=0.0, background="white"),
    "weak burst 0.5σ, ΔH=0, white": dict(make=make_hurst_burst_episode, magnitude=0.5,
                                         delta_hurst=0.0, background="white"),
    "short 8σ pulse (25 samples), AR(1)": dict(make=make_univariate_episode),
}
rows = []
for name, spec in cases.items():
    spec = dict(spec); make = spec.pop("make")
    estimates = {m: [] for m in "abcde"}
    for seed in range(40):
        ep = make(seed=seed, **spec); v, t0 = ep.values[:, 0], ep.event_time
        amp = detect_dfa(v, evt, DFAOnsetConfig(rule="amplitude"))
        dfa = detect_dfa(v, evt, DFAOnsetConfig(rule="dfa"))
        either = detect_dfa(v, evt, DFAOnsetConfig(rule="either"))
        cusum = (energy_cusum_onset(v, 400, amp.alarm_time, amp.decision_time)
                 if amp.detected else None)
        pairs = {"a": (amp.alarm_time, amp.alarm_time),
                 "b": (amp.alarm_time, refine_onset(v, amp, evt, DFAOnsetConfig()).onset_time),
                 "c": (amp.alarm_time, cusum), "d": (dfa.alarm_time, dfa.alarm_time),
                 "e": (either.alarm_time, refine_onset(v, either, evt, DFAOnsetConfig()).onset_time)}
        for m, (alarm, est) in pairs.items():
            estimates[m].append(None if alarm is None or alarm < t0 else abs(est - t0))
    for m, errs in estimates.items():
        hit = [e for e in errs if e is not None]
        rows.append({"case": name, "method": m, "detection": len(hit) / len(errs),
                     "median |error|": np.median(hit) if hit else np.nan,
                     "within ±16": np.mean([e is not None and e <= 16 for e in errs])})
pd.DataFrame(rows).pivot(index="method", columns="case",
                         values=["detection", "median |error|", "within ±16"]).round(2)"""),
    md("""**Reading the table honestly**

* On the Hurst and variance bursts, the DFA indicator detects far more often than amplitude
  EVT, and refinement brings the onset much closer to t* than the run start.
* The **energy CUSUM competitor (c) is as good as DFA refinement (b)** where both have an alarm:
  at the small scales used here log F(s) behaves like a detrended variance, so most of the gain
  comes from looking at innovation energy in a window, not from the scaling exponent itself.
* A 0.5σ burst is missed by everything.
* On a short, large pulse amplitude EVT is already exact; DFA refinement drifts early because
  the contrast is flat while the post-window still holds the whole pulse – keep `refine=False`
  or rule `"amplitude"` for such events."""),
]


notebooks["06_procedure_tools_graph.ipynb"] = [
    md("""# 6. The procedure: tools of the agent, a frozen plan, "when" and "where" on a graph

Every mathematical method of Graph-EVT-agent is a **tool**: a registered, deterministic function with a parameter
schema. The **procedure agent** runs a plan of tool calls (a `ProcedureSpec`) that is hashed before any data is
read, and it records every call. An LLM may *propose* a plan from the tool schema and the background, but numbers
come only from tools.

This notebook uses synthetic data with a known answer:
1. list the tools by step;
2. write a plan for "when";
3. run it and read the trace;
4. answer "where" without a graph and then on a graph, always against the empty graph;
5. let a (fake) LLM propose a plan.
"""),
    code(SETUP),
    code("""from graph_evt_agent import ProcedureAgent, ProcedureSpec, Step, default_registry
from graph_evt_agent.synthetic import make_propagation_episode
from graph_evt_agent import visualization as viz

registry = default_registry()
steps = {0: "input, data", 1: "indicators", 2: "clean background", 3: "scale", 4: "smooth, aggregate",
         5: "EVT threshold", 6: "event rule", 7: "calibration", 8: "where (per unit)", 9: "where (graph)"}
table = pd.DataFrame([{"step": t["step"], "stage": steps[t["step"]], "tool": t["name"], "what it does": t["summary"]}
                      for t in registry.describe()])
table[table.step > 0]"""),
    md("""## A plan for "when"

The data: 6 channels on a ring. A burst starts in channel `ch2` at point 420 and spreads to its neighbours. The
first 400 points are the background. The plan:
1. robust |z| against the background;
2. the mean of the 3 largest channels;
3. a GEV threshold on background block maxima (block 10, γ 0.99);
4. at least 3 points in a row."""),
    code("""episode = make_propagation_episode(n_channels=6, source=2, seed=1, baseline_size=400)
spec = ProcedureSpec("demo_when", (
    Step("data.range", "bg", params={"stop": 400}),
    Step("scale.robust_z", "z", ("x", "bg"), params={"sided": "two"}, why="scale every channel by its background"),
    Step("aggregate.over_units", "indicator", ("z",), params={"how": "top_k", "k": 3}, why="graph-level readout"),
    Step("threshold.gev_block", "gev", inputs={"series": "indicator"},
         params={"background": 400, "block": 10, "gamma": 0.99, "sidak": False}),
    Step("events.any_above", "over", inputs={"series": {"i": "indicator"}, "thresholds": {"i": "gev.thresholds.series"}}),
    Step("events.runs", "events", ("over",), params={"run": 3, "start": 400}),
), background=400, outputs={"events": "events", "threshold": "gev.thresholds.series"})

agent = ProcedureAgent(spec, registry)
print("plan:", *agent.plan(), sep="\\n  ")
run = agent.run({"x": episode.values})
print("\\nspec hash", run.spec_hash[:16], "| events", run.outputs["events"], "| truth", episode.event_time)
pd.DataFrame([c.as_dict() for c in run.trace])[["tool", "params", "output", "seconds"]]"""),
    code("""fig = viz.plot_ratio_events({"indicator": run.workspace["indicator"]},
                            {"indicator": run.outputs["threshold"]}, run.outputs["events"],
                            background=400, onset=episode.event_time, end=episode.event_time + 20)"""),
    md("""**The plan is frozen.** Changing a parameter after the agent was built is refused, so a result can never
come from a plan other than the one whose hash it reports."""),
    code("""agent.spec.steps[3].params["gamma"] = 0.5
try:
    agent.run({"x": episode.values})
except RuntimeError as error:
    print("refused:", error)"""),
    md("""## "Where": per unit first, then on the graph

The three per-unit measures are the same in every example:

* **latency**: when the unit first crosses its own EVT threshold persistently;
* **footprint**: the share of the event window in which the unit is above its own threshold;
* **residual z**: the unit's change beyond β × the common mode, in its idiosyncratic sd.

On the graph, the **cascade** reads the recruitment order along the edges: a source candidate precedes all its
neighbours."""),
    code("""R = registry
Z = R.call("scale.robust_z", episode.values, np.arange(400))
latency = R.call("where.latency", Z, background=400, block=3, gamma=0.99, run=2, reference=episode.event_time)
thr = R.call("where.thresholds", Z, np.arange(400))
footprint = R.call("where.footprint", Z, thr, slice(420, 450))
residual = R.call("where.residual_z", Z, slice(420, 450), slice(0, 400))
ring = np.eye(6, dtype=bool) | np.roll(np.eye(6, dtype=bool), 1, 1) | np.roll(np.eye(6, dtype=bool), -1, 1)
cascade = R.call("where.cascade", latency, ring, None)
print("true source:", episode.channel_names[episode.source], "| earliest:",
      [episode.channel_names[i] for i in cascade["first"]], "| sources by cascade:",
      [episode.channel_names[i] for i in cascade["sources"]])
print("agreement of footprint and residual z: ρ =", round(R.call("where.agreement", footprint, residual), 2))
fig = viz.plot_where_units(episode.channel_names, latency, footprint, residual, latency_label="points after onset")"""),
    code("""fig = viz.plot_graph_where(episode.channel_names, ring, latency, footprint)"""),
    md("""**A graph must beat the empty graph.** A learned model (GNN/GAT) is always fitted twice, on the graph and on the
empty graph, and `graph.value` decides with a rule fixed in advance. The graph has value only if all three hold:
(a) the mean gain is > 0, (b) the gain is > 0 on every seed, (c) the Nadeau–Bengio p over folds is < 0.05.
In the dissertation's three systems, no edge hypothesis has passed this rule yet. That is why the empty-graph
control is part of every graph run, not an option."""),
    code("""rng = np.random.default_rng(SEED)
empty = 0.80 + 0.01 * rng.normal(size=(3, 5))            # [seed, fold] scores on the empty graph
pd.DataFrame([{"case": name, **{k: v for k, v in R.call("graph.value", g, empty, test_train_ratio=0.25).items()
                                if k in ("gain_mean", "p", "a_mean_gain", "b_every_seed", "c_significant",
                                         "graph_has_value")}}
              for name, g in {"graph helps": empty + 0.04,
                              "graph helps on 2 of 3 seeds": empty + np.array([[0.04], [0.04], [-0.02]])}.items()])"""),
    md("""## An LLM may propose the plan, never the numbers

`SpecAdvisor` sends the tool schema and a summary of the **background only** to a chat client and parses the plan
it returns. The plan is validated against the registry and frozen before the agent reads the test part. Here a
fake client returns the plan above; an unknown tool or an out-of-range parameter is rejected."""),
    code("""import json
from graph_evt_agent import SpecAdvisor
from graph_evt_agent.agents import verify_numbers

class FakeClient:
    def __init__(self, reply): self.reply = reply
    def complete(self, system, user): return self.reply

fresh = ProcedureSpec.from_json(spec.to_json())
proposed = SpecAdvisor(FakeClient(fresh.to_json())).propose(episode.values[:400])
print("proposed plan accepted, hash", proposed.hash()[:16])
bad = json.loads(fresh.to_json()); bad["steps"][3]["params"]["gamma"] = 3
try:
    SpecAdvisor(FakeClient(json.dumps(bad))).propose(episode.values[:400])
except ValueError as error:
    print("rejected:", error)
result = ProcedureAgent(proposed, registry).run({"x": episode.values})
print("a review that invents a number is flagged:", verify_numbers("The event starts at 777.", result.evidence()))"""),
]

DATA_NOTE = """The data is downloaded once and checked (MD5 or SHA-256) by `graph_evt_agent.datasets`; a verified copy in
`$GRAPH_EVT_DATA` or in a sibling `dissertation-calculations/data` folder is used in place."""

notebooks["07_engine_cmapss.ipynb"] = [
    md("""# 7. Worked example: engine (C-MAPSS FD001)

**Event:** an engine's approach to failure, as an extreme event of its joint sensor state.
**Unit of a point:** one flight cycle.
**Data:** 100 turbofan engines run to failure, 14 informative sensors (NASA C-MAPSS).

The preset `engine_cmapss()` is the ten-step procedure for this system:
1. the indicator is the Mahalanobis distance from the first 60 cycles, with Ledoit–Wolf shrinkage;
2. the thresholds are GEV on 3-cycle block maxima (γ 0.99, 2 blocks in a row) and POT (u 0.8, γ 0.999, 3 cycles in
   a row);
3. a healthy check fits everything on cycles 1–30 and counts alarms on cycles 31–60;
4. "where" is answered per sensor and along the module graph.

""" + DATA_NOTE),
    code(SETUP),
    code("""import json
from pathlib import Path
from graph_evt_agent import worked_examples as WE, visualization as viz
from graph_evt_agent.presets import engine_cmapss

print(*[f"{s.tool:28s} {s.params}" for s in engine_cmapss().steps], sep="\\n")"""),
    code("""result = WE.engine()          # about two minutes: 100 engines, then the γ curve
summary = {k: result[k] for k in ("detected_gev", "detected_pot", "median_lead_gev", "median_lead_pot",
                                  "false_alarm_engines_gev", "false_alarm_engines_pot")}
summary"""),
    md("""## Does it reproduce the frozen numbers?"""),
    code("""expected = json.loads(Path("../examples/engine_cmapss/expected.json").read_text())
check = pd.DataFrame(WE.compare(result, expected))
print(f"{check.ok.sum()} of {len(check)} reproduced")
check[["key", "expected", "reproduced", "ok"]]"""),
    md("""## "When": one engine, and the γ curve"""),
    code("""ex = result["example"]; o = result["_runs"][ex["engine"]].outputs
fig = viz.plot_ratio_events({"Mahalanobis": o["indicator"]}, {"Mahalanobis": o["threshold_gev"]},
                            [(a, a + 1) for a in o["alarms_gev"][:1]], background=60, unit="cycle")
fig.axes[0].set_title(f"engine {ex['engine']} (life {ex['life']} cycles): first GEV alarm "
                      f"{ex['life'] - o['alarms_gev'][0]} cycles before failure", fontsize=9)
c = result["gamma_curve"]
fig = viz.plot_calibration([x["gamma"] for x in c], [x["false_alarm_engines"] for x in c], [x["nominal"] for x in c],
                           working=0.99, ylabel="share of engines with a false alarm")
pd.DataFrame(c).round(3)"""),
    md("""Detection before failure stays at 100 % for every γ. The share of engines with a false alarm on healthy cycles
falls from 0.67 to 0.26, but it stays far above the nominal rate: the healthy cycles of real engines already
drift."""),
    md("""## "Where": sensors and the module graph"""),
    code("""fig = viz.plot_where_units(ex["units"], ex["latency"], ex["footprint"], ex["residual_z"], ex["groups"],
                           latency_label="cycles before failure")
fig = viz.plot_graph_where(ex["units"], o["adjacency"], np.array(ex["latency"], float), ex["footprint"])
print("earliest module:", ex["earliest_module"], "| ρ(footprint, residual z) =", round(ex["rho"], 2))
print("all engines:", result["where_agreement"])"""),
    md("""Footprint and residual z agree in 99 of 100 engines (median ρ 0.62). An independent label of the fault exists
for FD003, the HPC or fan signature. Against it, the dissertation's GNN (occlusion of a module) matched in 87 of
100 engines, against 56 for always guessing the majority class; the cascade matched in only 52. On the grouped
split, no edge hypothesis has beaten the empty graph."""),
]

notebooks["08_market_sp500.ipynb"] = [
    md("""# 8. Worked example: market (S&P 500)

**Event:** a day of extreme market loss, as an extreme event of the common mode.
**Unit of a point:** one trading day.
**Data:** 470 stocks, 2013-02-11 … 2018-02-07; the background is the first 500 days.

""" + DATA_NOTE),
    code(SETUP),
    code("""import json
from pathlib import Path
from graph_evt_agent import worked_examples as WE, visualization as viz

result = WE.market()
print(result["stocks"], "stocks,", result["test_days"], "test days; threshold", round(result["threshold"], 6))
pd.Series(result["extreme_days"], name="loss L").to_frame()"""),
    code("""expected = json.loads(Path("../examples/market_sp500/expected.json").read_text())
check = pd.DataFrame(WE.compare(result, expected))
print(f"{check.ok.sum()} of {len(check)} reproduced")
check[["key", "expected", "reproduced", "ok"]]"""),
    md("""## "When": the common mode and its POT threshold; observed against expected days"""),
    code("""ws = result["_run"].workspace
fig = viz.plot_ratio_events({"L": ws["L"]}, {"L": result["threshold"]}, [(i, i + 1) for i in ws["extreme_days"]],
                            background=500, unit="trading day")
c = result["gamma_curve"]
fig = viz.plot_calibration([x["gamma"] for x in c], [x["observed"] for x in c], [x["expected"] for x in c],
                           working=0.998, ylabel="extreme days")
pd.DataFrame(c).round(3)"""),
    md("""Up to γ 0.97 the observed days follow the expected ones. Deeper in the tail the test period has many more
extreme days than the background predicts: 7 against 1.5 at γ 0.998. They come in clusters
(θ = 0.86 at a 5-day gap)."""),
    md("""## "Where": sectors beyond the market"""),
    code("""ex = result["example"]
table = pd.DataFrame({"footprint": ex["footprint"], "residual z": ex["residual_z"]}).sort_values("residual z",
                                                                                                ascending=False)
print("ρ per episode:", {k: round(v, 2) for k, v in result["where_rho"].items()}, "|", result["where_agreement"])
table.round(2)"""),
    md("""Footprint and residual z agree in all four episodes (p = 0.062 with four events). There is no independent
label of a market "source", so this agreement shows consistency, not correctness."""),
]

notebooks["09_brain_siena.ipynb"] = [
    md("""# 9. Worked example: brain (Siena scalp EEG, record PN13-3)

**Event:** a seizure, as an extreme event of rhythm, band energy, scaling and synchrony.
**Unit of a point:** one second.
**Data:** PhysioNet Siena Scalp EEG, record PN13-3: 3.5 h, 23 channels, one seizure at 7553–7704 s. The
background is the first hour.

This is the full procedure, with two paths:
* **main path**: 8 indicator families per channel (DWT energy 8–16, 4–8 and 2–4 Hz; θ/α/β rhythm peak; DFA F and α).
  Each is scaled by its robust z against the clean background, minus the recent past (300 points), averaged over 10
  and 30 points, and summarised by the median over channels. Thresholds are GEV on block maxima, with γ 0.99 split
  over 16 series. An event needs 10 points in a row.
* **rescue path**: the Kuramoto order parameter of the 8–16 Hz rhythm per hemisphere, through the same chain. Its
  events are kept only where the main path is silent.

""" + DATA_NOTE + """ The record is 577 MB."""),
    code(SETUP),
    code("""import json
from pathlib import Path
from graph_evt_agent import worked_examples as WE, visualization as viz
from graph_evt_agent.presets import brain_scalp_eeg
from graph_evt_agent.tools.where import POS_1020, hemisphere

pd.DataFrame([{"tool": s.tool, "why": s.why} for s in brain_scalp_eeg(512, [[0], [1]]).steps])"""),
    code("""result = WE.brain()           # about 15 s
{k: result[k] for k in ("onset", "end", "hit", "latency", "false_events", "false_per_hour", "artifact_points")}"""),
    code("""expected = json.loads(Path("../examples/brain_siena/expected.json").read_text())
check = pd.DataFrame(WE.compare(result, expected))
print(f"{check.ok.sum()} of {len(check)} reproduced (events identical to the dissertation's detector)")
check[["key", "ok"]]"""),
    md("""## "When": the main path around the seizure, and over the whole record"""),
    code("""o = result["_run"].outputs
for window in ((result["onset"] - 600, result["end"] + 300), None):
    fig = viz.plot_ratio_events(o["main"], o["thresholds_main"], o["events"], background=3600, onset=result["onset"],
                                end=result["end"], rescued=o["rescued"], window=window, unit="second")"""),
    code("""c = result["gamma_curve"]
fig = viz.plot_calibration([x["gamma"] for x in c], [x["false_per_hour"] for x in c],
                           [x["nominal_per_hour_bound"] for x in c], working=0.99, ylabel="false events per hour")
pd.DataFrame(c).round(2)"""),
    md("""**Read this honestly.** On this record the false-event rate does not fall as γ rises: the background has
excursions that are as extreme, against the recent past, as the seizure. Across the 13-patient cohort the rate falls
from 11.3 to 7.5 per hour over the same γ range, and all 38 seizures stay detected. At the working γ 0.99 the
cohort has 38 of 38 seizures and 610 false events in 68.2 h (8.94 per hour); the main path alone finds 37 of 38."""),
    md("""## "Where": channels and the scalp graph"""),
    code("""w = result["where"]
fig = viz.plot_where_units(result["channels"], w["latency"], w["footprint"], w["residual_z"],
                           [hemisphere(n) for n in result["channels"]], latency_label="seconds after onset")
fig = viz.plot_graph_where(result["channels"], w["adjacency"], np.array(w["latency"], float), w["footprint"],
                           positions=POS_1020)
print("earliest hemisphere:", w["earliest_hemisphere"], "| ρ(footprint, residual z) =", round(w["rho"], 2))"""),
    md("""The earliest channels on this record are on the left, where PN13's clinical focus is (left temporal). One
record is an illustration, not evidence. Across the cohort, graph ranking picked the side of the focus in 10 of 22
seizures and synchrony in 8 of 20, both at chance. Localisation on scalp EEG is not solved by this procedure."""),
]

only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
for name, cells in notebooks.items():
    if not name.startswith(only):
        continue
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    if "--execute" in sys.argv:
        NotebookClient(nb, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, ROOT / name)
    print("wrote", name)
