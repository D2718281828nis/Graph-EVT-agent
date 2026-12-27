"""The default catalog: every method of the procedure registered as a tool, by step.

| step | family | tools |
|---|---|---|
| 0 | input | ``input.inspect`` |
| 1 | signal, indicator | band-pass, AR whitening, wavelet energy, DFA, spectral rhythm, Kuramoto order, Mahalanobis, common mode |
| 2 | background | ``background.artifact_mask`` |
| 3 | scale | ``scale.robust_z``, ``scale.recent_past`` |
| 4 | smooth, aggregate | ``smooth.trailing_mean``, ``aggregate.over_units`` |
| 5 | threshold | ``threshold.gev_block``, ``threshold.pot``, ``threshold.sidak`` |
| 6 | events | ``events.runs``, ``events.alarms``, ``events.exceedances``, ``events.rescue``, ``events.decluster`` |
| 7 | calibration | ``calibration.run_probability``, ``calibration.exceedance_curve`` |
| 8 | where | ``where.latency``, ``where.thresholds``, ``where.footprint``, ``where.residual_z``, ``where.agreement``, ``where.sign_test`` |
| 9 | graph, where, model | structural graphs, ``graph.build``, ``where.cascade``, ``where.rank_sources``, ``model.gnn_gat``, ``graph.value`` |
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import GRAPH_METHODS, GraphConfig
from ..graph import build_graph
from ..input import InputInspector
from ..localization import rank_sources
from . import indicators as I
from . import processing as P
from . import signal as S
from . import where as W
from .registry import Param, ToolRegistry


def _per_item(fn):
    """Apply ``fn`` to an array, or to every value of a ``{name: array}`` bundle."""
    def wrapped(x: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(x, dict):
            return {k: fn(v, *args, **kwargs) for k, v in x.items()}
        return fn(x, *args, **kwargs)
    wrapped.__doc__ = fn.__doc__
    return wrapped


def _windows(x: Any, windows: tuple[int, ...]) -> Any:
    """Trailing means over each window; a bundle ``{name: Z}`` becomes ``{(name, w): mean}``."""
    if isinstance(x, dict):
        return {(k if isinstance(k, tuple) else (k,)) + (w,): P.trailing_mean(v, w) for k, v in x.items() for w in windows}
    return {w: P.trailing_mean(x, w) for w in windows}


def _gev_block(series: Any, background: int, block: int | None = None, gamma: float = 0.99, sidak: bool = True,
               mask: np.ndarray | None = None, skip: int = 0) -> dict:
    """GEV thresholds for one series or a bundle; block = the series' window (last key element) when not given."""
    bundle = series if isinstance(series, dict) else {"series": series}
    g = P.sidak(gamma, len(bundle)) if sidak else gamma
    out = {}
    for k, x in bundle.items():
        b = block if block is not None else int(k[-1] if isinstance(k, tuple) else k)
        out[k] = P.gev_threshold(P.block_maxima(x, b, background, mask, skip), g)
    return {"thresholds": {k: v[0] for k, v in out.items()}, "xi": {k: v[1] for k, v in out.items()},
            "gamma_per_series": g, "m": len(bundle)}


def _any_above(series: dict, thresholds: dict, skip: int = 0) -> np.ndarray:
    m = np.any([series[k] > thresholds[k] for k in thresholds], 0)
    m[:skip] = False
    return m


def _build_graph(baseline: np.ndarray, method: str = "partial", edge_rule: str = "threshold", top_k_edges: int = 2,
                 edge_threshold: float = 0.2, random_state: int = 0) -> Any:
    """Dependence graph from the background only; methods that need more samples than nodes refuse T < N."""
    T, N = np.asarray(baseline).shape
    if method in ("partial", "granger") and T < N:
        raise ValueError(f"graph method {method!r} needs more background samples than nodes (T = {T} < N = {N})")
    return build_graph(baseline, GraphConfig(method=method, edge_rule=edge_rule, top_k_edges=top_k_edges,
                                             edge_threshold=edge_threshold, random_state=random_state))


def _gnn_gat(episodes: list, adjacency: np.ndarray, epochs: int = 200, seed: int = 0) -> dict:
    """Fit the NumPy GNN/GAT on the graph **and** on the empty graph; returns both models (never one alone)."""
    from ..learning import GraphEpisode, GraphLearningConfig, GraphProcessModel
    eye = np.eye(len(adjacency), dtype=bool)
    out = {}
    for name, A in (("graph", adjacency), ("empty", eye)):
        eps = [GraphEpisode(e.features, A, e.source) for e in episodes]
        model = GraphProcessModel(GraphLearningConfig(epochs=epochs, random_state=seed))
        model.fit(eps)
        out[name] = model
    return out


def _occlusion(model: Any, features: np.ndarray, adjacency: np.ndarray, groups: list[str] | None = None) -> dict:
    """Importance of each node (or group): drop of the predicted source probability when its features are zeroed."""
    base = model.predict(features, adjacency)
    p0 = np.asarray(base.gat_probabilities)
    keys = sorted(set(groups)) if groups else list(range(len(features)))
    out = {}
    for key in keys:
        idx = [i for i, g in enumerate(groups) if g == key] if groups else [key]
        f = np.array(features, float, copy=True)
        f[idx] = 0.0
        out[key] = float((p0 - np.asarray(model.predict(f, adjacency).gat_probabilities))[idx].sum())
    return out


def default_registry() -> ToolRegistry:
    """A fresh registry with every tool of the procedure."""
    R = ToolRegistry()
    pos = {"low": 0}

    # ---------------------------------------------------------------------------------- 0 input
    R.tool("input.inspect", 0, "Check the input and profile it: 1-D or n-D, length, channel names.",
           ("source",), "PreparedInput")(lambda source: InputInspector().inspect(source))

    # ---------------------------------------------------------------------------------- 1 signal and indicators
    R.tool("signal.bandpass", 1, "Zero-phase Butterworth band-pass with a notch, then decimation; processed in padded chunks.",
           ("x",), "array [channel, sample]",
           fs=Param("float", required=True, low=0, doc="sampling rate, Hz"),
           low=Param("float", 1.0, "lower edge, Hz", **pos), high=Param("float", 45.0, "upper edge, Hz", **pos),
           order=Param("int", 4, "Butterworth order", low=1, high=10),
           notch=Param("float", 50.0, "notch frequency, Hz (None: no notch)", **pos),
           notch_q=Param("float", 30.0, "notch quality factor", **pos),
           decimate=Param("int", 1, "keep every n-th sample", low=1),
           chunk=Param("int", None, "chunk length, input samples (None: whole record)", low=1),
           pad=Param("int", 0, "padding on both sides of a chunk, input samples", **pos))(S.bandpass_decimate)
    R.tool("signal.ar_fit", 1, "Least-squares AR(p) coefficients with intercept, per channel (whitening model).",
           ("x",), "array [channel, p + 1]", order=Param("int", 8, "AR order p", low=1))(S.ar_fit)
    R.tool("signal.ar_innovations", 1, "AR one-step prediction errors (whitened signal); first p samples are 0.",
           ("x", "coef"), "array [channel, sample]")(S.ar_innovations)
    R.tool("indicator.wavelet_energy", 1,
           "Energy of orthonormal DWT details per frame and channel (log10 absolute or relative): band energy.",
           ("y",), "array [point, channel, level]",
           frame=Param("int", required=True, low=2, doc="samples per point"),
           wavelet=Param("choice", "db2", "wavelet", choices=("haar", "db2", "db4")),
           levels=Param("int", 6, "decomposition depth", low=1), keep=Param("int", 6, "details kept, finest first", low=1),
           scale=Param("choice", "log10", "log10 of energy, or share of the total", choices=("log10", "relative")),
           chunk=Param("int", 300, "points per computation chunk", low=1),
           dtype=Param("choice", "float64", "storage precision", choices=("float64", "float32", "float16")))(I.wavelet_energy)
    R.tool("indicator.dfa", 1, "DFA fluctuation F and exponent α in a causal window ending at each point (whitened input).",
           ("e",), "(F, alpha) arrays [point, channel]",
           frame=Param("int", required=True, low=2, doc="samples per point"),
           window=Param("int", 4, "window length, points", low=1),
           scales=Param("ints", (4, 8, 16, 32, 64, 128), "box sizes, samples", low=2),
           min_start=Param("int", 0, "first usable sample (AR order)", **pos),
           chunk=Param("int", 300, "points per computation chunk", low=1),
           dtype=Param("choice", "float64", "storage precision", choices=("float64", "float32", "float16")))(I.dfa_window)
    R.tool("indicator.log_spectrum", 1, "log10 Hann power spectrum of each frame and channel.",
           ("x",), "(logspec [point, channel, bin], freqs)",
           frame=Param("int", required=True, low=2, doc="samples per point"), fs=Param("float", required=True, low=0),
           fmin=Param("float", 1.0, "lowest bin, Hz", **pos), fmax=Param("float", 64.0, "highest bin, Hz", **pos),
           chunk=Param("int", 300, "points per computation chunk", low=1),
           dtype=Param("choice", "float64", "storage precision", choices=("float64", "float32", "float16")))(I.log_spectrum)
    R.tool("indicator.rhythm_peak", 1, "Prominence of a band's spectral peak over the spectrum median, causal smoothing.",
           ("logspec", "freqs"), "array [point, channel, band]",
           bands=Param("mapping", required=True, doc="{name: (low Hz, high Hz)}"),
           fmin=Param("float", 1.0, **pos), fmax=Param("float", 45.0, **pos),
           smooth=Param("int", 5, "causal smoothing, points", low=1))(I.rhythm_peak)
    R.tool("indicator.kuramoto_order", 1,
           "Kuramoto order parameter R(t) of a rhythm over a channel group (Morlet phase): synchrony as a time series.",
           ("x",), "array [point, group, frequency]",
           fs=Param("float", required=True, low=0), groups=Param("any", required=True, doc="lists of channel indices"),
           freqs=Param("floats", (11.3,), "Morlet centre frequencies, Hz", low=0),
           cycles=Param("float", 6.0, "Morlet cycles", low=1), frame=Param("int", 128, "decimated samples per point", low=1),
           decimate=Param("int", 4, low=1), low=Param("float", 1.0, **pos), high=Param("float", 45.0, **pos),
           order=Param("int", 4, low=1), notch=Param("float", 50.0, **pos), notch_q=Param("float", 30.0, **pos),
           chunk=Param("int", None, low=1), pad=Param("int", 0, **pos),
           dtype=Param("choice", "float64", "storage precision", choices=("float64", "float32", "float16")))(I.kuramoto_order)
    R.tool("indicator.mahalanobis", 1,
           "Mahalanobis distance from the background (Ledoit–Wolf precision = weighted graph of partial correlations).",
           ("X", "rows"), "array [point] (and per-column terms)",
           contributions=Param("bool", False, "also return per-column terms"))(I.mahalanobis)
    R.tool("indicator.common_mode", 1, "Mean over all units (sign −1 turns returns into losses): the shared part of an event.",
           ("X",), "array [point]", sign=Param("float", 1.0, "multiplier"))(I.common_mode)

    # ---------------------------------------------------------------------------------- 2 background
    R.tool("background.artifact_mask", 2,
           "Flag background points far from the background (Mahalanobis > median + k·MAD, capped, widened).",
           ("X",), "bool array [background]",
           background=Param("int", required=True, low=1, doc="background length, points"),
           k_mad=Param("float", 3.0, **pos), cap=Param("float", 0.25, low=0, high=1), widen=Param("int", 2, **pos))(P.artifact_mask)

    # ---------------------------------------------------------------------------------- 3 scale
    R.tool("scale.robust_z", 3, "Robust z against the (clean) background: (x − median) / (1.4826·MAD).",
           ("X", "rows"), "array or bundle",
           sided=Param("choice", "two", "'two': |z|; 'one': signed z", choices=("one", "two")),
           fill_nan=Param("float", 0.0, "value for NaN (None keeps NaN)"))(_per_item(P.robust_z))
    R.tool("scale.standard_z", 3, "Standard z against the background: (x − mean) / sd.",
           ("X", "rows"), "array or bundle",
           sided=Param("choice", "two", "'two': |z|; 'one': signed z", choices=("one", "two")))(_per_item(P.standard_z))
    R.tool("scale.recent_past", 3, "Subtract the recent past: median of block medians over the previous span, one block back.",
           ("Z",), "array or bundle",
           block=Param("int", 10, "block, points", low=1), span=Param("int", 300, "span, points", low=1),
           min_blocks=Param("int", 6, low=1))(_per_item(P.recent_past))

    # ---------------------------------------------------------------------------------- 4 smooth and aggregate
    R.tool("smooth.trailing_mean", 4, "Mean over the last w points, for each window (bundle keys gain the window).",
           ("x",), "bundle", windows=Param("ints", (10, 30), "windows, points", low=1))(_windows)
    R.tool("aggregate.over_units", 4, "One value per point over units: median, quantile, top-k mean, mean or max.",
           ("Z",), "array or bundle",
           how=Param("choice", "median", choices=("median", "quantile", "top_k", "mean", "max")),
           q=Param("float", 0.8, low=0, high=1), k=Param("int", 3, low=1))(_per_item(P.aggregate))

    # ---------------------------------------------------------------------------------- 5 thresholds
    R.tool("threshold.gev_block", 5,
           "GEV on maxima of clean background blocks (block = smoothing window); Šidák split over the series.",
           ("series", "mask"), "{thresholds, xi, gamma_per_series, m}",
           background=Param("int", required=True, low=1), block=Param("int", None, "block, points (None: the window)", low=1),
           gamma=Param("float", 0.99, "level of the whole path", low=0, high=1), sidak=Param("bool", True),
           skip=Param("int", 0, "background start-up excluded", **pos))(_gev_block)
    R.tool("threshold.pot", 5, "Peaks over threshold: GPD over the u_q quantile; level exceeded with probability 1 − γ.",
           ("x",), "(threshold, xi)",
           u_q=Param("float", 0.8, low=0, high=1), gamma=Param("float", 0.999, low=0, high=1))(P.pot_threshold)
    R.tool("threshold.sidak", 5, "Per-series level γ^(1/m) for m series combined by 'any above'.",
           (), "float", gamma=Param("float", 0.99, low=0, high=1), m=Param("int", 1, low=1))(P.sidak)

    # ---------------------------------------------------------------------------------- 6 events
    R.tool("events.any_above", 6, "Points where any series of a path is above its threshold.",
           ("series", "thresholds"), "bool array", skip=Param("int", 0, **pos))(_any_above)
    R.tool("events.runs", 6, "Events: runs of at least r points above threshold; runs closer than gap merge.",
           ("mask",), "list of (start, end)",
           run=Param("int", 10, low=1), gap=Param("int", 0, **pos), start=Param("int", 0, **pos))(P.runs)
    R.tool("events.alarms", 6, "Alarm times: r exceedances in a row (on block maxima if block > 1).",
           ("x", "threshold"), "list of points",
           run=Param("int", 3, low=1), block=Param("int", 1, low=1), start=Param("int", 0, **pos))(P.alarms)
    R.tool("events.exceedances", 6, "Every point (block) above the threshold after start (r = 1).",
           ("x", "threshold"), "list of points", block=Param("int", 1, low=1), start=Param("int", 0, **pos))(P.exceedances)
    R.tool("events.rescue", 6, "Keep secondary-path events only where the primary path is silent.",
           ("primary", "secondary"), "list of (start, end)", separation=Param("int", 10, **pos))(P.rescue)
    R.tool("events.decluster", 6, "Runs declustering: clusters, extremal index θ, Poisson p of the cluster count.",
           ("positions",), "dict", gaps=Param("ints", (1, 5, 10, 20, 40), low=0),
           expected=Param("float", None, "expected number of exceedances", **pos))(P.decluster)

    # ---------------------------------------------------------------------------------- 7 calibration
    R.tool("calibration.run_probability", 7, "P(at least one run of r exceedances among n blocks): nominal false-alarm rate.",
           (), "float", p=Param("float", required=True, low=0, high=1), n_blocks=Param("int", required=True, low=1),
           run=Param("int", 1, low=1))(P.run_probability)
    R.tool("calibration.exceedance_curve", 7, "Observed against expected exceedances of the POT level, over a γ grid.",
           ("background", "test"), "list of {gamma, observed, expected}",
           gammas=Param("floats", (0.9, 0.95, 0.97, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999), low=0, high=1),
           u_q=Param("float", 0.9, low=0, high=1))(P.exceedance_curve)

    # ---------------------------------------------------------------------------------- 8 where, per unit
    R.tool("where.latency", 8, "First persistent crossing of each unit's own GEV threshold, relative to a reference.",
           ("Z",), "array [unit]",
           background=Param("int", required=True, low=1), block=Param("int", 3, low=1),
           gamma=Param("float", 0.99, low=0, high=1), run=Param("int", 3, low=1),
           reference=Param("int", None, "event time"),
           relative_to_end=Param("bool", False, "latency relative to the end of the series"),
           start=Param("int", None, "first point searched (default: end of the background)", low=0))(W.unit_latency)
    R.tool("where.thresholds", 8, "Each unit's own POT threshold over the background.",
           ("Z", "rows"), "array [unit]", u_q=Param("float", 0.9, low=0, high=1),
           gamma=Param("float", 0.99, low=0, high=1))(W.unit_thresholds)
    R.tool("where.footprint", 8, "Share of the event window in which each unit is above its own threshold.",
           ("Z", "thresholds", "window"), "array [unit]")(W.footprint)
    R.tool("where.residual_z", 8, "Unit change beyond β × common-mode change, in idiosyncratic sd (β, sd before the event).",
           ("V", "event", "pre"), "array [unit]",
           change=Param("choice", "from_pre", choices=("from_pre", "level")), sign=Param("float", 1.0))(W.residual_z)
    R.tool("where.agreement", 8, "Spearman ρ between footprint and residual z: consistency, not correctness.",
           ("footprint_values", "residual_values"), "float")(W.agreement)
    R.tool("where.sign_test", 8, "Share of events with ρ > 0, median and binomial p against chance.",
           ("rhos",), "dict")(W.sign_test)

    # ---------------------------------------------------------------------------------- 9 graph
    R.tool("graph.scalp", 9, "Structural scalp graph: 10–20 electrodes within a grid distance.",
           (), "bool adjacency", names=Param("strs", required=True), max_distance=Param("float", 1.8, **pos))(W.scalp_adjacency)
    R.tool("graph.groups", 9, "Structural graph of groups: cliques of a group (sector, module) plus linked groups.",
           (), "bool adjacency", groups=Param("strs", required=True),
           links=Param("pairs", None, "linked group pairs"))(W.group_adjacency)
    R.tool("graph.build", 9, "Dependence graph from the background only (correlation, partial, lagged, Granger, AR, DFA, "
           "Kuramoto phase locking, ensemble); refuses T < N where the method needs T > N.",
           ("baseline",), "GraphResult",
           method=Param("choice", "partial", choices=tuple(sorted(GRAPH_METHODS))),
           edge_rule=Param("choice", "threshold", choices=("threshold", "topk")),
           top_k_edges=Param("int", 2, low=1), edge_threshold=Param("float", 0.2, **pos),
           random_state=Param("int", 0, **pos))(_build_graph)
    R.tool("where.cascade", 9, "Recruitment order along the graph: who crosses first, share of later neighbours.",
           ("latency", "adjacency", "groups"), "dict")(W.cascade)
    R.tool("where.rank_sources", 9, "Transparent source ranking P(s): peak, energy, latency, degree, neighbour response.",
           ("values", "event_time", "adjacency", "location", "scale"), "SourceRanking",
           window=Param("int", 12, "points after the event", low=1))(rank_sources)
    R.tool("model.gnn_gat", 9, "NumPy GNN/GAT on node features, fitted on the graph and on the empty graph (paired).",
           ("episodes", "adjacency"), "{graph: model, empty: model}",
           epochs=Param("int", 200, low=1), seed=Param("int", 0, **pos))(_gnn_gat)
    R.tool("model.occlusion", 9, "Node or group importance: drop of the predicted source probability when zeroed.",
           ("model", "features", "adjacency", "groups"), "dict")(_occlusion)
    R.tool("graph.value", 9, "Decision on graph value over the empty graph: mean gain, every seed, Nadeau–Bengio p.",
           ("metric_graph", "metric_empty"), "dict",
           test_train_ratio=Param("float", 0.25, **pos), alpha=Param("float", 0.05, low=0, high=1))(W.graph_value)
    _register_data_tools(R)
    return R


def _hstack(arrays: list) -> np.ndarray:
    return np.hstack([np.asarray(a, dtype=np.float64).reshape(len(a), -1) for a in arrays])


def _group_mean(values: Any, groups: list[str], min_size: int = 1) -> dict:
    v = np.asarray(values, float)
    names = sorted(set(groups))
    out = {}
    for g in names:
        idx = [i for i, x in enumerate(groups) if x == g]
        if len(idx) >= min_size:
            out[g] = float(v[idx].mean())
    return out


def _run_legacy(values: Any, evt: dict | None = None, graph: dict | None = None, onset: dict | None = None) -> Any:
    from ..config import EVTConfig
    from ..onset import DFAOnsetConfig
    from ..pipeline import GraphEVTPipeline
    pipe = GraphEVTPipeline(EVTConfig(**evt) if evt else EVTConfig(), GraphConfig(**graph) if graph else GraphConfig(),
                            onset=DFAOnsetConfig(**onset) if onset else None)
    return pipe.run_detailed(values)


def _register_data_tools(R: ToolRegistry) -> None:
    """Bookkeeping tools of step 0: they reshape and select data, they compute nothing."""
    R.tool("data.rows", 0, "A row range (negative start counts from the end).", (), "slice",
           start=Param("int", None), stop=Param("int", None))(lambda start=None, stop=None: slice(start, stop))
    R.tool("data.range", 0, "Row indices start … stop − 1.", (), "array",
           start=Param("int", 0), stop=Param("int", required=True))(lambda start=0, stop=None: np.arange(start, stop))
    R.tool("data.slice", 0, "Part of an array along an axis.", ("x",), "array",
           start=Param("int", None), stop=Param("int", None), axis=Param("int", 0, low=0))(
        lambda x, start=None, stop=None, axis=0: (x if hasattr(x, "record") else np.asarray(x))[
            (slice(None),) * axis + (slice(start, stop),)])
    R.tool("data.hstack", 0, "Columns of several arrays side by side (3-D arrays flattened per row).",
           ("arrays",), "array")(_hstack)
    R.tool("data.bundle", 0, "Named series, processed together by bundle-aware tools.", ("items",), "dict")(lambda items: dict(items))
    R.tool("data.clean_rows", 0, "Indices of background points not flagged by the artifact mask.", ("mask",), "array")(
        lambda mask: np.flatnonzero(~np.asarray(mask, bool)))
    R.tool("data.merge_events", 0, "Events of two paths together, sorted (never merged).", ("a", "b"), "list")(
        lambda a, b: sorted(list(a) + list(b)))
    R.tool("data.group_mean", 0, "Mean of a per-unit value within each group (groups smaller than min_size dropped).",
           ("values", "groups"), "dict", min_size=Param("int", 1, low=1))(_group_mean)
    R.tool("data.negate", 0, "−x (returns → losses).", ("x",), "array")(lambda x: -np.asarray(x, dtype=float))
    R.tool("data.length", 0, "Number of points.", ("x",), "int")(lambda x: len(x))
    R.tool("pipeline.graph_evt", 0, "The 0.2.0 GraphEVTPipeline in one call (legacy preset).", ("values",), "PipelineResult",
           evt=Param("mapping", None), graph=Param("mapping", None), onset=Param("mapping", None))(_run_legacy)
