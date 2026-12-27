"""Steps 8–9 — "where": per-unit measures, the cascade along graph edges, structural graphs and the graph-value test.

The three per-unit measures are defined identically for every system:

* **latency** — first persistent crossing of the unit's own EVT threshold (fitted on the background);
* **footprint** — share of the event window in which the unit is above its own threshold (for a one-point event,
  the share of the units of a group above their thresholds);
* **residual z** — the unit's change minus β × the common-mode change, in units of its idiosyncratic sd, with β and
  sd estimated before the event.

The agreement of footprint and residual z shows that the answer is consistent; it does not show that it is correct.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .processing import block_maxima, gev_threshold, pot_threshold


def unit_latency(Z: np.ndarray, background: int, block: int = 3, gamma: float = 0.99, run: int = 3,
                 reference: int | None = None, relative_to_end: bool = False, start: int | None = None) -> np.ndarray:
    """First persistent crossing of each unit's own GEV threshold after the background, in points; NaN if none.

    Thresholds: GEV on background block maxima of each column of ``Z``; persistence: ``run`` blocks in a row; the
    search starts at ``start`` (default: the end of the background).
    Values are relative to ``reference`` (for example the event time) when it is given, or to the end of the
    series with ``relative_to_end`` (negative: points before the end, as cycles before failure).
    """
    Z = np.asarray(Z, float)
    out = np.full(Z.shape[1], np.nan)
    nb = len(Z) // block
    for j in range(Z.shape[1]):
        bm = Z[: nb * block, j].reshape(-1, block).max(1)
        thr, _ = gev_threshold(block_maxima(Z[:, j], block, background), gamma)
        count = 0
        for i in range((background if start is None else start) // block, nb):
            count = count + 1 if bm[i] > thr else 0
            if count == run:
                out[j] = (i - run + 1) * block
                break
    if relative_to_end:
        return out - len(Z)
    return out if reference is None else out - reference


def unit_thresholds(Z: np.ndarray, rows: np.ndarray | slice, u_q: float = 0.9, gamma: float = 0.99) -> np.ndarray:
    """Each unit's own POT threshold over the background ``rows``."""
    Z = np.asarray(Z, float)
    return np.array([pot_threshold(Z[rows, j], u_q, gamma)[0] for j in range(Z.shape[1])])


def footprint(Z: np.ndarray, thresholds: np.ndarray, window: np.ndarray | slice | int | None = None) -> np.ndarray:
    """Share of the event window (all rows if None) in which each unit is above its own threshold."""
    Z = np.asarray(Z, float)
    rows = Z if window is None else np.atleast_2d(Z[window]) if np.isscalar(window) else Z[window]
    return (rows > thresholds).mean(0)


def residual_z(V: np.ndarray, event: np.ndarray | slice, pre: np.ndarray | slice, change: str = "from_pre",
               sign: float = 1.0) -> np.ndarray:
    """Unit change beyond the common mode, in idiosyncratic sd.

    β and the idiosyncratic sd of every unit come from a regression of the centred unit on the centred common mode
    (the mean over units) over ``pre``. ``change='from_pre'``: change = mean over ``event`` minus mean over ``pre``;
    ``change='level'``: change = the value at ``event`` itself (for one-day events such as market losses).
    """
    V = np.asarray(V, float)
    m = V.mean(1)
    Xp = V[pre] - V[pre].mean(0)
    mp = m[pre] - m[pre].mean()
    beta = Xp.T @ mp / (mp @ mp)
    idio = (Xp - np.outer(mp, beta)).std(0)
    if change == "from_pre":
        delta = (V[event].mean(0) - V[pre].mean(0)) - beta * (m[event].mean() - m[pre].mean())
    else:
        delta = V[event] - beta * m[event]
    return sign * delta / idio


def agreement(footprint_values, residual_values) -> float:
    """Spearman ρ between the footprint and the residual z over units (arrays, or dicts aligned by key)."""
    if isinstance(footprint_values, dict):
        keys = [k for k in footprint_values if k in residual_values]
        footprint_values = [footprint_values[k] for k in keys]
        residual_values = [residual_values[k] for k in keys]
    return float(stats.spearmanr(footprint_values, residual_values)[0])


def sign_test(rhos: np.ndarray) -> dict:
    """How many per-event ρ are positive, the median and the one-sided binomial p of that many under chance (0.5)."""
    r = np.asarray(rhos, float)
    r = r[np.isfinite(r)]
    k = int((r > 0).sum())
    return {"events": len(r), "positive": k, "median": float(np.median(r)) if len(r) else float("nan"),
            "p": float(stats.binomtest(k, len(r), 0.5, alternative="greater").pvalue) if len(r) else float("nan")}


def cascade(latency: np.ndarray, adjacency: np.ndarray, groups: list[str] | None = None) -> dict:
    """Recruitment order along the graph: who crosses first, and whether a node precedes its neighbours.

    For every node with a latency: the share of its neighbours that cross later (or never). A source candidate is a
    node that precedes all of its neighbours; ``earliest_group`` is the group of the earliest node(s).
    """
    lat = np.asarray(latency, float)
    A = np.asarray(adjacency, bool).copy()
    np.fill_diagonal(A, False)
    big = np.where(np.isfinite(lat), lat, np.inf)
    lead = np.full(len(lat), np.nan)
    for i in np.flatnonzero(np.isfinite(lat)):
        nb = np.flatnonzero(A[i])
        if len(nb):
            lead[i] = float((big[nb] > big[i]).mean())
    order = [int(i) for i in np.argsort(big, kind="stable") if np.isfinite(big[i])]
    first = [i for i in order if big[i] == big[order[0]]] if order else []
    out = {"order": order, "lead_share": lead, "sources": [int(i) for i in np.flatnonzero(lead == 1.0)], "first": first}
    if groups is not None and first:
        names = sorted({groups[i] for i in first})
        out["earliest_group"] = names[0] if len(names) == 1 else names
    return out


# ---------------------------------------------------------------------------------------------------- graphs
POS_1020 = {
    "Fp1": (-1, 4), "Fp2": (1, 4),
    "F9": (-4, 3), "F7": (-3, 3), "F3": (-1.5, 3), "Fz": (0, 3), "F4": (1.5, 3), "F8": (3, 3), "F10": (4, 3),
    "Fc5": (-2.25, 2), "Fc1": (-0.75, 2), "Fc2": (0.75, 2), "Fc6": (2.25, 2),
    "T3": (-3, 1), "C3": (-1.5, 1), "Cz": (0, 1), "C4": (1.5, 1), "T4": (3, 1),
    "Cp5": (-2.25, 0), "Cp1": (-0.75, 0), "Cp2": (0.75, 0), "Cp6": (2.25, 0),
    "T5": (-3, -1), "P3": (-1.5, -1), "Pz": (0, -1), "P4": (1.5, -1), "T6": (3, -1),
    "P9": (-4, -1.5), "P10": (4, -1.5), "O1": (-1, -2), "O2": (1, -2)}
"""Schematic 10–20 scalp positions (x to the right, y forward), grid step 1–1.5."""


def hemisphere(name: str) -> str:
    """``L`` (odd number), ``R`` (even number) or ``Z`` (midline) of a 10–20 electrode name."""
    if name.lower().endswith("z"):
        return "Z"
    return "L" if int("".join(ch for ch in name if ch.isdigit())) % 2 else "R"


def scalp_adjacency(names: list[str], max_distance: float = 1.8) -> np.ndarray:
    """Structural scalp graph: electrodes at most ``max_distance`` apart on the 10–20 grid."""
    lower = {k.lower(): v for k, v in POS_1020.items()}
    xy = np.array([lower[n.lower()] for n in names], float)
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    A = D <= max_distance
    np.fill_diagonal(A, True)
    return A


def group_adjacency(groups: list[str], links: list[tuple[str, str]] | None = None) -> np.ndarray:
    """Units joined when they share a group (cliques: sectors, modules) or their groups are linked (module chain)."""
    links = set(links or []) | {(b, a) for a, b in (links or [])}
    n = len(groups)
    A = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            A[i, j] = groups[i] == groups[j] or (groups[i], groups[j]) in links
    return A


def nadeau_bengio(diffs: np.ndarray, test_train_ratio: float) -> dict:
    """Corrected resampled t-test of the per-fold differences ``M(graph) − M(empty)``, one-sided, and a sign test."""
    d = np.asarray(diffs, float)
    J = len(d)
    sd2 = d.var(ddof=1) if J > 1 else 0.0
    t = d.mean() / np.sqrt((1 / J + test_train_ratio) * sd2) if sd2 > 0 else (np.inf if d.mean() > 0 else 0.0)
    p = float(stats.t.sf(t, J - 1)) if J > 1 else float("nan")
    k = int((d > 0).sum())
    return {"mean": float(d.mean()), "t": float(t), "df": J - 1, "p": p,
            "sign_p": float(stats.binomtest(k, J, 0.5, alternative="greater").pvalue) if J else float("nan")}


def graph_value(metric_graph: np.ndarray, metric_empty: np.ndarray, test_train_ratio: float, alpha: float = 0.05) -> dict:
    """Pre-registered decision on the value of a graph over the same model on the empty graph.

    ``metric_*`` are ``[seed, fold]`` scores of the same folds. The graph has value only if (a) the mean gain over
    seeds is > 0, (b) the gain is > 0 on every seed and (c) the Nadeau–Bengio p over folds (seed-averaged) is < α.
    """
    g, e = np.atleast_2d(np.asarray(metric_graph, float)), np.atleast_2d(np.asarray(metric_empty, float))
    if g.shape != e.shape:
        raise ValueError("graph and empty-graph scores must cover the same seeds and folds")
    gain_by_seed = (g - e).mean(1)
    test = nadeau_bengio((g - e).mean(0), test_train_ratio)
    a, b, c = bool(gain_by_seed.mean() > 0), bool((gain_by_seed > 0).all()), bool(test["p"] < alpha)
    return {"gain_mean": float(gain_by_seed.mean()), "gain_by_seed": gain_by_seed.tolist(), **test,
            "a_mean_gain": a, "b_every_seed": b, "c_significant": c, "graph_has_value": a and b and c}
