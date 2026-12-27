"""Matplotlib figures for detection, labelling, training quality and evaluation.

Install the optional extra with ``pip install 'graph-evt-agent[viz]'``. Every
function returns the ``matplotlib.figure.Figure`` so callers can save it
(``fig.savefig("training.png", dpi=150)``) or embed it in a notebook.
Colors keep a fixed meaning: heuristic = aqua, GNN = blue, GAT = orange,
1-D route = violet, n-D route = pink; training curves are solid and
validation curves dashed.
"""

from collections.abc import Sequence
from importlib import import_module
from typing import Any

import numpy as np

COLORS = {"heuristic": "#1baf7a", "gnn": "#2a78d6", "gat": "#eb6834"}
LABELS = {"heuristic": "Heuristic ranker", "gnn": "GNN", "gat": "GAT"}
ALARM = "#e34948"
MUTED = "#52514e"
NEUTRAL = "#b8b7b1"
ROUTE_COLORS = {"1-d": "#4a3aa7", "n-d": "#e87ba4"}
# Pseudo-labels come from the heuristic ranker, so they share its color.
ORIGIN_COLORS = {"manual": "#4a3aa7", "pseudo": COLORS["heuristic"], "abstained": NEUTRAL}


def _pyplot() -> Any:
    try:
        return import_module("matplotlib.pyplot")
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError("plotting requires matplotlib: pip install "
                          "'graph-evt-agent[viz]'") from error


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def plot_detection(result: Any, timestamps: Sequence[float] | None = None,
                   channel_names: Sequence[str] | None = None) -> Any:
    """Indicator vs. POT/GPD threshold and, for n-D, the source ranking."""
    plt = _pyplot()
    detection = result.detection
    names = list(channel_names or result.input_profile.channel_names)
    time = np.arange(len(detection.indicator)) if timestamps is None else np.asarray(timestamps)
    panels = 2 if result.ranking is not None else 1
    fig, axes = plt.subplots(panels, 1, figsize=(11, 3.4 * panels), constrained_layout=True,
                             squeeze=False)
    ax = axes[0, 0]
    ax.plot(time, detection.indicator, color=COLORS["gnn"], linewidth=1.2, label="EVT indicator")
    ax.axhline(detection.alarm_threshold, color=ALARM, linestyle="--", linewidth=1.5,
               label="POT/GPD alarm threshold")
    if detection.time_index is not None:
        ax.axvline(time[detection.time_index], color=MUTED, linewidth=1.5, label="first alarm")
    ax.set(title=f"EVT detection ({result.input_profile.kind})", ylabel="robust top-k score")
    ax.legend(loc="upper left", frameon=False)
    _style(ax)
    if result.ranking is not None:
        ax = axes[1, 0]
        weights = np.empty(len(names))
        weights[result.ranking.node_ids] = result.ranking.probabilities
        colors = [COLORS["gnn"] if node == result.ranking.source else NEUTRAL
                  for node in range(len(names))]
        ax.bar(names, weights, color=colors, edgecolor="white", linewidth=2)
        ax.set(title="Transparent source ranking (highlighted = top source)",
               ylabel="relative weight", ylim=(0, 1))
        _style(ax)
    return fig


def plot_labelled_recording(values: np.ndarray, labels: Any, series_id: str | None = None,
                            channel_names: Sequence[str] | None = None,
                            baseline_size: int | None = None) -> Any:
    """Stacked channels with every detected event marked by label origin."""
    plt = _pyplot()
    data = np.asarray(values, dtype=float)
    data = data[:, None] if data.ndim == 1 else data
    episodes = [item for item in labels.episodes
                if series_id is None or item.series_id == series_id]
    names = list(channel_names or (episodes[0].channel_names if episodes else
                                   [f"channel_{i}" for i in range(data.shape[1])]))
    spread = 1.2 * max(float(np.nanmax(np.abs(data - np.nanmedian(data, axis=0)))), 1e-9)
    fig, ax = plt.subplots(figsize=(12, 0.7 * data.shape[1] + 2.5), constrained_layout=True)
    for node in range(data.shape[1]):
        offset = -node * spread
        ax.plot(data[:, node] - np.median(data[:, node]) + offset, color=MUTED, linewidth=0.6)
        ax.text(-0.01 * len(data), offset, names[node], ha="right", va="center", fontsize=9)
    if baseline_size:
        ax.axvspan(0, baseline_size, color="#e6e5e0", alpha=0.6, label="baseline")
    seen = set()
    for item in episodes:
        color = ORIGIN_COLORS[item.origin]
        label = None if item.origin in seen else f"{item.origin} label"
        seen.add(item.origin)
        ax.axvline(item.event_time, color=color, linewidth=1.6, label=label)
        if item.source is not None:
            ax.scatter([item.event_time], [-item.source * spread], s=70, color=color,
                       edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{item.source_name}\n{item.confidence:.2f}",
                        (item.event_time, spread * 0.5), fontsize=8, color=MUTED,
                        ha="center", va="bottom")
    ax.set_ylim(-(data.shape[1] - 0.4) * spread, 1.1 * spread)
    ax.set(title="Detected episodes and source labels (dot = labelled source, weight)",
           xlabel="sample", yticks=[])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return fig


def plot_training_history(report_or_history: Any, axes: Sequence[Any] | None = None) -> Any:
    """Loss and top-1 accuracy per epoch for GNN and GAT (train solid, val dashed)."""
    plt = _pyplot()
    history = getattr(report_or_history, "history", report_or_history)
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    else:
        fig = axes[0].figure
    epochs = history["epoch"]
    best = getattr(report_or_history, "best_epoch", None)
    for ax, metric, title in ((axes[0], "loss", "Cross-entropy loss"),
                              (axes[1], "accuracy", "Top-1 accuracy")):
        for model in ("gnn", "gat"):
            for split, style in (("train", "-"), ("val", "--")):
                series = np.asarray(history[f"{model}_{split}_{metric}"], dtype=float)
                if np.isfinite(series).any():
                    ax.plot(epochs, series, style, color=COLORS[model], linewidth=2,
                            label=f"{LABELS[model]} {'train' if split == 'train' else 'validation'}")
        if best is not None:
            ax.axvline(best, color=MUTED, linestyle=":", linewidth=1.5,
                       label=f"best validation epoch ({best})")
        ax.set(title=title, xlabel="epoch")
        if metric == "accuracy":
            ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False)
        _style(ax)
    return fig


def plot_model_comparison(report: Any, split: str = "validation", ax: Any = None) -> Any:
    """Grouped bars of Top-1, Top-k and MRR for heuristic, GNN and GAT."""
    plt = _pyplot()
    metrics = report.validation_metrics if split == "validation" else report.train_metrics
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    else:
        fig = ax.figure
    methods = [method for method in ("heuristic", "gnn", "gat") if method in metrics]
    k = metrics[methods[0]].k if methods else 3
    groups = ["top1", "topk", "mrr"]
    width = 0.8 / max(len(methods), 1)
    for index, method in enumerate(methods):
        heights = [getattr(metrics[method], name) for name in groups]
        positions = np.arange(len(groups)) + (index - (len(methods) - 1) / 2) * width
        ax.bar(positions, heights, width * 0.92, color=COLORS[method], label=LABELS[method])
        for x, y in zip(positions, heights):
            if np.isfinite(y):
                ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=8, color=MUTED)
    count = metrics[methods[0]].n if methods else 0
    ax.set_xticks(np.arange(len(groups)), ["Top-1", f"Top-{k}", "MRR"])
    ax.set(ylim=(0, 1.12), title=f"Source localization on {split} (n={count})")
    ax.legend(frameon=False, loc="upper left", ncol=3)
    _style(ax)
    return fig


def plot_confusion(report: Any, method: str = "gat", channel_names: Sequence[str] | None = None,
                   ax: Any = None) -> Any:
    """Validation confusion matrix of true vs. predicted source."""
    plt = _pyplot()
    matrix = report.confusion(method)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    else:
        fig = ax.figure
    if matrix is None:
        ax.text(0.5, 0.5, "no validation episodes", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
        return fig
    image = ax.imshow(matrix, cmap="Blues")
    names = list(channel_names or range(len(matrix)))
    ax.set_xticks(range(len(matrix)), names, rotation=45)
    ax.set_yticks(range(len(matrix)), names)
    for (row, column), value in np.ndenumerate(matrix):
        if value:
            ax.text(column, row, str(value), ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "#0b0b0b", fontsize=9)
    ax.set(title=f"{LABELS.get(method, method)} validation confusion",
           xlabel="predicted source", ylabel="true source")
    fig.colorbar(image, ax=ax, shrink=0.8)
    return fig


def plot_training_report(report: Any, channel_names: Sequence[str] | None = None) -> Any:
    """Dashboard: learning curves, model comparison and both confusion matrices."""
    plt = _pyplot()
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    plot_training_history(report, [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])])
    plot_model_comparison(report, ax=fig.add_subplot(grid[0, 2]))
    plot_confusion(report, "gnn", channel_names, fig.add_subplot(grid[1, 0]))
    plot_confusion(report, "gat", channel_names, fig.add_subplot(grid[1, 1]))
    ax = fig.add_subplot(grid[1, 2])
    ax.set_axis_off()
    short = {"heuristic": "heuristic", "gnn": "GNN", "gat": "GAT"}
    rows = [[row["split"][:5], short[row["method"]], row["n"], f"{row['top1']:.2f}",
             f"{row['mrr']:.2f}", f"{row['nll']:.2f}"] for row in report.summary_table()]
    if rows:
        table = ax.table(cellText=rows, colLabels=["split", "model", "n", "top-1", "MRR", "NLL"],
                         colWidths=[0.15, 0.22, 0.11, 0.15, 0.15, 0.15], loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.4)
    ax.set_title(f"Metrics (split by {report.split_unit})")
    fig.suptitle("GraphProcessModel training quality")
    return fig


def plot_attention(prediction: Any, channel_names: Sequence[str] | None = None,
                   ax: Any = None) -> Any:
    """Heatmap of the episode-specific GAT attention matrix (row i attends to j)."""
    plt = _pyplot()
    attention = np.asarray(prediction.attention)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
    else:
        fig = ax.figure
    image = ax.imshow(attention, cmap="Blues", vmin=0, vmax=1)
    names = list(channel_names or range(len(attention)))
    ax.set_xticks(range(len(names)), names, rotation=45)
    ax.set_yticks(range(len(names)), names)
    ax.set(title=f"GAT attention (GAT source: {names[prediction.gat_source]})",
           xlabel="attended neighbor j", ylabel="node i")
    fig.colorbar(image, ax=ax, shrink=0.8)
    return fig


def plot_evaluation(report: Any) -> Any:
    """Detection outcomes per route and n-D localization ranks per method."""
    plt = _pyplot()
    summary = report.summary()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    outcomes = ["hit", "miss", "early_alarm", "false_alarm", "correct_rejection"]
    routes = list(summary)
    width = 0.8 / max(len(routes), 1)
    for index, route in enumerate(routes):
        positions = np.arange(len(outcomes)) + (index - (len(routes) - 1) / 2) * width
        axes[0].bar(positions, [summary[route][name] for name in outcomes], width * 0.92,
                    color=ROUTE_COLORS.get(route, NEUTRAL), label=f"{route} cases")
    axes[0].set_xticks(np.arange(len(outcomes)), [name.replace("_", "\n") for name in outcomes])
    axes[0].set(title="Detection outcomes by route", ylabel="cases")
    axes[0].legend(frameon=False)
    _style(axes[0])
    ax = axes[1]
    nd = summary.get("n-d")
    methods = [m for m in ("heuristic", "gnn", "gat") if nd and nd.get(f"{m}_n")]
    if not methods:
        ax.text(0.5, 0.5, "no localized n-D cases", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
        return fig
    names = ["top1", f"top{report.k}", "mrr"]
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        positions = np.arange(len(names)) + (index - (len(methods) - 1) / 2) * width
        heights = [nd[f"{method}_{name}"] for name in names]
        ax.bar(positions, heights, width * 0.92, color=COLORS[method],
               label=f"{LABELS[method]} (n={nd[f'{method}_n']})")
    ax.set_xticks(np.arange(len(names)), ["Top-1", f"Top-{report.k}", "MRR"])
    ax.set(ylim=(0, 1.1), title="n-D source localization")
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    return fig


def plot_temporal_graph(values: np.ndarray, graph: Any, event_time: int | None = None) -> Any:
    """Signal windows, kept-edge arc diagram, dense vs. pruned weights, features.

    ``graph`` is a :class:`~graph_evt_agent.temporal.TemporalGraph`. Arc
    opacity and width follow edge weight; the event onset is marked in red.
    """
    plt = _pyplot()
    data = np.asarray(values, dtype=float).reshape(-1)
    starts = np.asarray(graph.window_starts)
    width = getattr(graph, "window_size", None) or (
        int(starts[1] - starts[0]) if len(starts) > 1 else len(data))
    centres = np.minimum(starts + width / 2, len(data) - 1)
    weights = np.asarray(graph.adjacency, dtype=float)
    fig, axes = plt.subplot_mosaic([["signal"] * 3, ["arcs"] * 3, ["dense", "kept", "features"]],
                                   figsize=(13, 10), constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1, 1.2, 1.6]})
    ax = axes["signal"]
    ax.plot(np.arange(len(data)), data, color=MUTED, linewidth=1)
    ax.plot(centres, np.full(len(centres), data.min()), "|", color=NEUTRAL, markersize=8)
    ax.set(title="Signal and window centres (graph nodes)", xlabel="sample")
    ax = axes["arcs"]
    rows, cols = np.nonzero(np.triu(weights > 0, 1))
    top = max(float(np.ptp(centres)), 1.0)
    for i, j in zip(rows, cols):
        span = abs(centres[j] - centres[i])
        angle = np.linspace(0, np.pi, 40)
        ax.plot((centres[i] + centres[j]) / 2 + span / 2 * np.cos(angle),
                span / 2 * np.sin(angle), color=COLORS["gnn"],
                alpha=0.15 + 0.7 * weights[i, j], linewidth=0.4 + 1.6 * weights[i, j])
    strength = weights.sum(axis=1) - 1
    ax.scatter(centres, np.zeros(len(centres)), s=16 + 48 * strength / max(strength.max(), 1e-12),
               color=MUTED, zorder=3)
    ax.set(ylim=(-0.03 * top, 0.55 * top), yticks=[], xlabel="window centre (sample)",
           title=f"Kept edges – {graph.method}, density {graph.density:.2f}")
    for name in ("signal", "arcs"):
        if event_time is not None:
            axes[name].axvline(event_time, color=ALARM, linewidth=1.2, label="event onset")
        axes[name].set_xlim(0, len(data) - 1)
        _style(axes[name])
    if event_time is not None:
        axes["signal"].legend(frameon=False, loc="upper left")
    dense = graph.full_weights if graph.full_weights is not None else weights
    for name, matrix, title in (("dense", dense, "Dense edge weights"),
                                ("kept", weights, "Kept edge weights")):
        image = axes[name].imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        axes[name].set(title=title, xlabel="node j", ylabel="node i")
    fig.colorbar(image, ax=[axes["dense"], axes["kept"]], shrink=0.8, label="weight")
    features = np.asarray(graph.features, dtype=float)
    span = np.ptp(features, axis=0)
    scaled = (features - features.min(axis=0)) / np.where(span > 0, span, 1)
    axes["features"].imshow(scaled.T, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    names = list(getattr(graph, "feature_names", range(features.shape[1])))
    axes["features"].set_yticks(range(len(names)), names)
    axes["features"].set(title="Node features (min–max per row)", xlabel="node")
    return fig


# ---------------------------------------------------------------------------------------------------- procedure figures
EVENT = "#2a78d6"
RESCUE = "#eb6834"
TRUTH = "#fbe3d6"


def _label(key: Any) -> str:
    return " ".join(map(str, key)) if isinstance(key, tuple) else str(key)


def plot_ratio_events(series: dict, thresholds: dict, events: Sequence[tuple[int, int]], *, background: int,
                      onset: int | None = None, end: int | None = None, rescued: Sequence[tuple[int, int]] = (),
                      window: tuple[int, int] | None = None, unit: str = "point", ax: Any = None) -> Any:
    """'When': the largest ratio of a path's series to their EVT thresholds, the level 1, events and the truth.

    ``series`` and ``thresholds`` share keys (one path); a ratio above 1 means some series is above its threshold.
    """
    plt = _pyplot()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(10, 3.2))
    ratio = np.max([np.asarray(series[k]) / thresholds[k] for k in thresholds], 0)
    t = np.arange(len(ratio))
    lo, hi = window if window else (0, len(ratio))
    ax.axvspan(0, background, color="#f1f0ec", lw=0, label="background")
    if onset is not None:
        ax.axvspan(onset, end if end is not None else onset + 1, color=TRUTH, lw=0, label="annotated event")
    ax.plot(t[lo:hi], ratio[lo:hi], color=MUTED, lw=0.7, label="max ratio to EVT threshold")
    ax.axhline(1.0, color=ALARM, lw=1, ls="--", label="threshold")
    top = np.nanmax(ratio[lo:hi]) * 1.05
    for a, b in events:
        if b > lo and a < hi:
            color = RESCUE if (a, b) in set(map(tuple, rescued)) else EVENT
            ax.plot([max(a, lo), min(b, hi)], [top, top], color=color, lw=4, solid_capstyle="butt")
    ax.plot([], [], color=EVENT, lw=4, label="event")
    if len(rescued):
        ax.plot([], [], color=RESCUE, lw=4, label="rescue event")
    ax.set_xlim(lo, hi)
    ax.set_xlabel(unit)
    ax.set_ylabel("ratio")
    ax.legend(frameon=False, fontsize=7, ncol=6, loc="upper left", bbox_to_anchor=(0, -0.2))
    _style(ax)
    return fig


def plot_calibration(gammas: Sequence[float], observed: Sequence[float], nominal: Sequence[float], *,
                     working: float | None = None, ylabel: str = "false alarms", ax: Any = None) -> Any:
    """Observed against nominal false alarms as the EVT level γ varies (x = 1 − γ, log scale, reversed)."""
    plt = _pyplot()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(4.6, 3.6))
    q = 1 - np.asarray(gammas, float)
    ax.plot(q, nominal, "--", color=MUTED, lw=1.1, label="nominal (from γ)")
    ax.plot(q, observed, "-o", color=EVENT, ms=4, lw=1.4, label="observed")
    if working is not None:
        w = np.isclose(gammas, working)
        ax.scatter(q[w], np.asarray(observed)[w], s=120, facecolor="none", edgecolor=ALARM, lw=1.4, zorder=3,
                   label=f"working point γ = {working}")
    ax.set_xscale("log")
    if np.all(np.asarray(observed) > 0) and np.all(np.asarray(nominal) > 0):
        ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("1 − γ (background exceedance probability)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    return fig


def plot_where_units(names: Sequence[str], latency: Sequence[float], footprint: Sequence[float],
                     residual: Sequence[float], groups: Sequence[str] | None = None, *, latency_label: str = "latency",
                     top: int = 12) -> Any:
    """'Where' per unit: latency of the first ``top`` units (lollipop) over footprint against residual z (scatter)."""
    plt = _pyplot()
    fig, (a, b) = plt.subplots(2, 1, figsize=(5, 7), gridspec_kw={"hspace": 0.4})
    names, lat = list(names), np.asarray(latency, float)
    groups = list(groups) if groups is not None else ["unit"] * len(names)
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e87ba4", "#b08900", "#52514e"]
    color = {g: palette[i % len(palette)] for i, g in enumerate(dict.fromkeys(groups))}
    order = [i for i in np.argsort(np.where(np.isfinite(lat), lat, np.inf), kind="stable") if np.isfinite(lat[i])][:top][::-1]
    y = np.arange(len(order))
    x0 = min(0.0, float(np.nanmin(lat))) if len(order) else 0.0
    a.hlines(y, x0, lat[order], color="#e6e5e0", lw=1.2)
    a.scatter(lat[order], y, s=36, color=[color[groups[i]] for i in order], zorder=3)
    a.set_yticks(y)
    a.set_yticklabels([names[i] for i in order], fontsize=7)
    a.set_xlabel(latency_label)
    a.set_title(f"first {len(order)} units to cross their own EVT threshold", fontsize=9)
    b.scatter(footprint, residual, s=32, color=[color[g] for g in groups], zorder=3)
    for i in np.argsort(residual)[::-1][:6]:
        b.annotate(names[i], (footprint[i], residual[i]), fontsize=6.5, color=MUTED, xytext=(3, 3), textcoords="offset points")
    b.axhline(0, color=MUTED, lw=0.7, ls=":")
    b.set_xlabel("footprint (share above own EVT threshold)")
    b.set_ylabel("residual z beyond the common mode")
    if len(color) > 1:
        from matplotlib.lines import Line2D
        b.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=g) for g, c in color.items()], fontsize=6.5,
                 frameon=False)
    for ax in (a, b):
        _style(ax)
    return fig


def plot_graph_where(names: Sequence[str], adjacency: np.ndarray, latency: Sequence[float], footprint: Sequence[float],
                     positions: dict[str, tuple[float, float]] | None = None, order: Sequence[int] = (),
                     ax: Any = None) -> Any:
    """Graph panel: nodes coloured by latency and sized by footprint; arrows go from the earliest nodes to their
    neighbours that cross next (ties are not ordered). ``order`` is accepted for compatibility and not used."""
    plt = _pyplot()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(5, 5))
    n = len(names)
    if positions is None:
        ang = 2 * np.pi * np.arange(n) / n
        xy = np.column_stack([np.cos(ang), np.sin(ang)])
    else:
        lower = {k.lower(): v for k, v in positions.items()}
        xy = np.array([lower[str(m).lower()] for m in names], float)
    A = np.asarray(adjacency, bool)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j]:
                ax.plot(*xy[[i, j]].T, color="#e6e5e0", lw=0.8, zorder=1)
    lat = np.asarray(latency, float)
    finite = np.isfinite(lat)
    sc = ax.scatter(xy[finite, 0], xy[finite, 1], c=lat[finite], cmap="viridis_r", s=60 + 400 * np.asarray(footprint)[finite],
                    edgecolor="white", zorder=3)
    ax.scatter(xy[~finite, 0], xy[~finite, 1], color=NEUTRAL, s=40, zorder=2)
    for i, m in enumerate(names):
        ax.annotate(str(m), xy[i], fontsize=6.5, ha="center", va="center", color="black", zorder=4)
    levels = sorted(set(lat[finite]))
    if len(levels) >= 2:                      # recruitment: from the earliest nodes to their neighbours of the next level
        first = [i for i in range(n) if lat[i] == levels[0]]
        second = [i for i in range(n) if lat[i] == levels[1]]
        for i in first:
            for j in second:
                if A[i, j]:
                    ax.annotate("", xy[j], xy[i], arrowprops={"arrowstyle": "-|>", "color": ALARM, "lw": 1.1}, zorder=5)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="latency")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("graph: colour = latency, size = footprint, arrows = earliest nodes → next neighbours", fontsize=8)
    return fig
