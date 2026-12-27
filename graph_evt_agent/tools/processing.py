"""Steps 2–7 — clean background, scaling, smoothing, aggregation, EVT thresholds, event rules and calibration.

All windows, blocks, runs and gaps are in points of the series they act on.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from scipy import stats

from .indicators import mahalanobis, median_fill


# ---------------------------------------------------------------------------------------------------- step 2
def artifact_mask(X: np.ndarray, background: int, k_mad: float = 3.0, cap: float = 0.25, widen: int = 2) -> np.ndarray:
    """Background points whose joint feature vector is far from the background, ``[background]`` bool.

    Distance: Mahalanobis with a Ledoit–Wolf precision fitted on the whole background. A point is flagged when its
    distance is above median + ``k_mad``·1.4826·MAD; if more than ``cap`` of the points are flagged, only the top
    ``cap`` share is kept. Each flag is widened by ``widen`` points on both sides.
    """
    Xf = median_fill(X, slice(0, background))
    d0 = mahalanobis(Xf[:background], np.arange(background))
    med = np.median(d0)
    mad = 1.4826 * np.median(np.abs(d0 - med))
    flag = d0 > med + k_mad * mad
    if flag.mean() > cap:
        flag = d0 >= np.quantile(d0, 1 - cap)
    art = np.zeros(background, bool)
    for k in np.flatnonzero(flag):
        art[max(0, k - widen):k + widen + 1] = True
    return art


# ---------------------------------------------------------------------------------------------------- step 3
def robust_z(X: np.ndarray, rows: np.ndarray | slice, sided: str = "two", fill_nan: float | None = 0.0) -> np.ndarray:
    """``(x − median) / (1.4826·MAD)`` per column over ``rows``; ``sided='two'`` returns |z|, ``'one'`` keeps the sign."""
    X = np.asarray(X, dtype=np.float64)
    med = np.nanmedian(X[rows], 0)
    mad = 1.4826 * np.nanmedian(np.abs(X[rows] - med), 0)
    Z = (X - med) / np.where(mad > 0, mad, 1e-9)
    if fill_nan is not None:
        Z = np.nan_to_num(Z, nan=fill_nan)
    return np.abs(Z) if sided == "two" else Z


def standard_z(X: np.ndarray, rows: np.ndarray | slice, sided: str = "two") -> np.ndarray:
    """``(x − mean) / sd`` per column over ``rows`` (sd with ddof 0); ``sided='two'`` returns |z|."""
    X = np.asarray(X, dtype=np.float64)
    Z = (X - X[rows].mean(0)) / X[rows].std(0)
    return np.abs(Z) if sided == "two" else Z


def recent_past(Z: np.ndarray, block: int = 10, span: int = 300, min_blocks: int = 6) -> np.ndarray:
    """``Z`` minus its recent past: the median of the medians of ``block``-point blocks over the previous ``span`` points.

    The reference of a point ends one block before the point's own block, so a point never enters its own reference.
    The first blocks, which have fewer than ``min_blocks`` blocks behind them, use the first available reference.
    """
    Z = np.asarray(Z, dtype=float)
    one_d = Z.ndim == 1
    Z2 = Z[:, None] if one_d else Z
    nb = len(Z2) // block
    bmed = np.median(Z2[: nb * block].reshape(nb, block, -1), 1)
    k = span // block
    ref = np.full_like(bmed, np.nan)
    for i in range(nb):
        lo = max(0, i - k + 1)
        if i - lo + 1 >= min_blocks:
            ref[i] = np.median(bmed[lo:i + 1], 0)
    ref = np.vstack([np.full((1, ref.shape[1]), np.nan), ref[:-1]])            # shift by one block
    first = np.flatnonzero(np.isfinite(ref[:, 0]))
    if len(first):
        ref[: first[0]] = ref[first[0]]
    base = np.repeat(ref, block, 0)
    base = np.vstack([base, np.repeat(base[-1:], len(Z2) - len(base), 0)])
    out = Z2 - base
    return out[:, 0] if one_d else out


# ---------------------------------------------------------------------------------------------------- step 4
def trailing_mean(Z: np.ndarray, window: int) -> np.ndarray:
    """Mean over the last ``window`` points (the first ``window − 1`` points repeat the first full mean)."""
    Z = np.asarray(Z, dtype=float)
    one_d = Z.ndim == 1
    Z2 = Z[:, None] if one_d else Z
    c = np.cumsum(np.vstack([np.zeros((1, Z2.shape[1])), Z2]), 0)
    out = (c[window:] - c[:-window]) / window
    out = np.vstack([np.repeat(out[:1], window - 1, 0), out])
    return out[:, 0] if one_d else out


def aggregate(Z: np.ndarray, how: str = "median", q: float = 0.8, k: int = 3) -> np.ndarray:
    """One value per point over units: ``median``, ``quantile`` (q), ``top_k`` (mean of the k largest), ``mean``, ``max``."""
    Z = np.asarray(Z, dtype=float)
    if how == "median":
        return np.median(Z, 1)
    if how == "quantile":
        return np.quantile(Z, q, 1)
    if how == "top_k":
        return np.sort(Z, 1)[:, -k:].mean(1)
    if how == "mean":
        return Z.mean(1)
    if how == "max":
        return Z.max(1)
    raise ValueError(f"unknown aggregate {how!r}")


# ---------------------------------------------------------------------------------------------------- step 5
def gev_fit(x: np.ndarray):
    """Maximum-likelihood GEV ``(c, loc, scale)`` (scipy parametrisation, ξ = −c), best of several starting points."""
    x = np.asarray(x, float)
    sc0 = x.std() * np.sqrt(6) / np.pi + 1e-12
    loc0 = x.mean() - 0.5772 * sc0
    best, best_nll = None, np.inf
    for start in [None] + [(c0, loc0, sc0) for c0 in (-0.3, -0.1, 0.0, 0.1, 0.3)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = stats.genextreme.fit(x) if start is None else stats.genextreme.fit(x, start[0], loc=start[1], scale=start[2])
                nll = stats.genextreme.nnlf(fit, x)
            if np.isfinite(nll) and nll < best_nll:
                best, best_nll = fit, nll
        except Exception:  # noqa: BLE001, S110 — a failed start is skipped, the others remain
            pass
    return best


def block_maxima(x: np.ndarray, block: int, background: int | tuple[int, int],
                 mask: np.ndarray | None = None, skip: int = 0) -> np.ndarray:
    """Maxima of the non-overlapping ``block``-point blocks of the background.

    A block is dropped if any of its points is in ``mask`` (artifacts) or if it starts before ``skip``.
    """
    b0, b1 = (0, int(background)) if np.isscalar(background) else map(int, background)
    x = np.asarray(x, float)
    n = (b1 - b0) // block
    xs = x[b0: b0 + n * block].reshape(n, block)
    keep = np.ones(n, bool)
    if mask is not None:
        m = np.zeros(b1, bool)
        m[: min(len(mask), b1)] = np.asarray(mask, bool)[:b1]
        keep &= ~m[b0: b0 + n * block].reshape(n, block).any(1)
    keep &= b0 + np.arange(n) * block >= skip
    return xs.max(1)[keep]


def gev_threshold(maxima: np.ndarray, gamma: float) -> tuple[float, float]:
    """Level exceeded by a background block maximum with probability ``1 − γ``; returns ``(threshold, ξ)``."""
    c, loc, scale = gev_fit(maxima)
    return float(stats.genextreme.ppf(gamma, c, loc, scale)), float(-c)


def pot_threshold(x: np.ndarray, u_q: float = 0.8, gamma: float = 0.999) -> tuple[float, float]:
    """Peaks-over-threshold level exceeded by a background point with probability ``1 − γ``; returns ``(threshold, ξ)``.

    A generalized Pareto distribution is fitted to the excesses over the ``u_q`` quantile (best of several starting
    points); the level is ``u + GPD⁻¹(1 − (1 − γ)/p_u)``. If no fit converges, the empirical ``γ``-quantile is
    returned with ξ = NaN.
    """
    x = np.asarray(x, float)
    u = np.quantile(x, u_q)
    excess = x[x > u] - u
    best, best_nll = None, np.inf
    for start in [None, -0.2, 0.0, 0.2]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = stats.genpareto.fit(excess, floc=0) if start is None else \
                    stats.genpareto.fit(excess, start, floc=0, scale=excess.mean())
                nll = stats.genpareto.nnlf(fit, excess)
            if np.isfinite(nll) and nll < best_nll:
                best, best_nll = fit, nll
        except Exception:  # noqa: BLE001, S110 — a failed start is skipped
            pass
    if best is None:
        return float(np.quantile(x, gamma)), float("nan")
    xi, _, beta = best
    pu = (x > u).mean()
    return float(u + stats.genpareto.ppf(1 - (1 - gamma) / pu, xi, 0, beta)), float(xi)


def sidak(gamma: float, m: int) -> float:
    """Per-series level ``γ^(1/m)`` that keeps the level of m series combined by 'any above' at γ (independent series)."""
    return float(gamma ** (1.0 / m))


# ---------------------------------------------------------------------------------------------------- step 6
def runs(mask: np.ndarray, run: int, gap: int = 0, start: int = 0) -> list[tuple[int, int]]:
    """Events ``(start, end)`` (end exclusive): runs of at least ``run`` true points; runs closer than ``gap`` merge."""
    m = np.asarray(mask, bool).copy()
    m[:start] = False
    ev, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            if j - i + 1 >= run:
                ev.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    out: list[tuple[int, int]] = []
    for a, b in ev:
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def alarms(x: np.ndarray, threshold: float, run: int, block: int = 1, start: int = 0) -> list[int]:
    """Alarm times: every point (block) at which a run of ``run`` exceedances is first completed, reported at the run's
    start, in points of ``x``. With ``block > 1`` the series is replaced by its block maxima."""
    x = np.asarray(x, float)
    s = x if block == 1 else x[: len(x) // block * block].reshape(-1, block).max(1)
    mask, out, count = s > threshold, [], 0
    for i in range(start // block, len(s)):
        count = count + 1 if mask[i] else 0
        if count == run:
            out.append((i - run + 1) * block)
    return out


def exceedances(x: np.ndarray, threshold: float, block: int = 1, start: int = 0) -> list[int]:
    """Every point (block start) after ``start`` whose value (block maximum) is above the threshold."""
    x = np.asarray(x, float)
    s = x if block == 1 else x[: len(x) // block * block].reshape(-1, block).max(1)
    i0 = start // block
    return [int(i) * block for i in np.flatnonzero(s[i0:] > threshold) + i0]


def rescue(primary: list[tuple[int, int]], secondary: list[tuple[int, int]], separation: int = 10) -> list[tuple[int, int]]:
    """Secondary events kept only where the primary path is silent: no overlap and ≥ ``separation`` points away."""
    return [(a, b) for a, b in secondary if all(b + separation <= c or a >= d + separation for c, d in primary)]


def decluster(positions: list[int], gaps: tuple[int, ...] = (1, 5, 10, 20, 40), expected: float | None = None) -> dict:
    """Runs declustering: exceedances no more than g points apart form one cluster.

    For each gap: number of clusters, the extremal-index estimate θ = clusters / exceedances and, when ``expected``
    (the expected number of exceedances) is given, the Poisson tail probability of so many clusters.
    """
    pos = sorted(positions)
    out = {}
    for g in gaps:
        n = 0 if not pos else 1 + sum(1 for a, b in itertools.pairwise(pos) if b - a > g)
        row = {"clusters": n, "theta": n / len(pos) if pos else float("nan")}
        if expected is not None:
            row["poisson_p"] = float(stats.poisson.sf(n - 1, expected)) if n else 1.0
        out[f"gap_{g}"] = row
    return out


# ---------------------------------------------------------------------------------------------------- step 7
def run_probability(p: float, n_blocks: int, run: int) -> float:
    """Probability of at least one run of ``run`` exceedances among ``n_blocks`` independent blocks (probability p)."""
    state = np.zeros(run + 1)
    state[0] = 1.0
    for _ in range(n_blocks):
        nxt = np.zeros(run + 1)
        nxt[run] = state[run]
        for k in range(run):
            nxt[0] += state[k] * (1 - p)
            nxt[k + 1] += state[k] * p
        state = nxt
    return float(state[run])


def exceedance_curve(background: np.ndarray, test: np.ndarray, gammas: tuple[float, ...], u_q: float = 0.9) -> list[dict]:
    """Observed against expected exceedances of the POT level fitted on ``background``, for each γ (r = 1)."""
    test = np.asarray(test, float)
    rows = []
    for g in gammas:
        thr, _ = pot_threshold(background, u_q, g)
        rows.append({"gamma": g, "observed": int((test > thr).sum()), "expected": (1 - g) * len(test)})
    return rows
