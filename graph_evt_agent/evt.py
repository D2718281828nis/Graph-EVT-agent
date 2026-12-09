"""Leakage-safe multichannel POT/GPD detection."""

import numpy as np
from scipy.stats import genpareto

from .config import EVTConfig
from .models import EVTDetection


def _as_2d(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("values must be a finite [time, channel] array")
    return data


def pot_threshold(baseline_indicator: np.ndarray, tail_quantile: float,
                  alarm_probability: float) -> float:
    """POT/GPD alarm threshold of a baseline indicator.

    ``q_EVT = u + GPD⁻¹((γ − q) / (1 − q))`` with ``u`` the ``q``-quantile of the baseline and the
    GPD fitted to the excesses over ``u``; with fewer than five excesses the empirical
    ``γ``-quantile is used. Shared by :func:`detect` and the DFA detector in :mod:`.onset`.
    """
    u = float(np.quantile(baseline_indicator, tail_quantile))
    excess = baseline_indicator[baseline_indicator > u] - u
    if len(excess) >= 5 and np.any(excess > 0):
        shape, _, gpd_scale = genpareto.fit(excess, floc=0)
        conditional = (alarm_probability - tail_quantile) / (1 - tail_quantile)
        return u + float(genpareto.ppf(conditional, shape, loc=0, scale=gpd_scale))
    return float(np.quantile(baseline_indicator, alarm_probability))


def persistent_runs(hits: np.ndarray, start: int, persistence: int) -> np.ndarray:
    """Start indices ``t >= start`` of every run ``hits[t : t + persistence]`` that is all true."""
    if persistence < 1:
        raise ValueError("persistence must be positive")
    hits = np.asarray(hits, dtype=bool)
    if len(hits) < persistence:
        return np.zeros(0, dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(hits, persistence).all(axis=1)
    found = np.flatnonzero(windows)
    return found[found >= start]


def first_persistent_run(hits: np.ndarray, start: int, persistence: int) -> int | None:
    """First start ``t >= start`` of ``persistence`` consecutive hits; the alarm is raised at
    ``t + persistence - 1``. ``None`` if there is no such run."""
    runs = persistent_runs(hits, start, persistence)
    return int(runs[0]) if len(runs) else None


def detect(values: np.ndarray, config: EVTConfig) -> EVTDetection:
    """Fit the baseline tail and find the first persistent post-baseline alarm."""
    data = _as_2d(values)
    if config.baseline_size >= len(data):
        raise ValueError("baseline_size must leave post-baseline observations")
    base = data[: config.baseline_size]
    location = np.median(base, axis=0)
    mad = np.median(np.abs(base - location), axis=0)
    scale = np.maximum(1.4826 * mad, config.epsilon)
    z = np.abs(data - location) / scale
    k = min(config.top_k, data.shape[1])
    indicator = np.mean(np.partition(z, -k, axis=1)[:, -k:], axis=1)

    threshold = pot_threshold(indicator[: config.baseline_size], config.tail_quantile,
                              config.alarm_probability)
    found = first_persistent_run(indicator > threshold, config.baseline_size,
                                 config.persistence)
    return EVTDetection(found is not None, found, threshold, indicator, location, scale)



def find_events(detection: EVTDetection, config: EVTConfig,
                refractory: int = 50) -> list[int]:
    """Return every persistent post-baseline alarm onset, declustered.

    After an onset the detector waits ``refractory`` samples and then until the
    indicator falls back below the frozen threshold before it can re-arm, so a
    single long excursion yields one event.
    """
    if refractory < 0:
        raise ValueError("refractory must be non-negative")
    hits = detection.indicator > detection.alarm_threshold
    onsets: list[int] = []
    start, last = config.baseline_size, len(hits) - config.persistence
    while start <= last:
        if bool(np.all(hits[start : start + config.persistence])):
            onsets.append(start)
            start += max(refractory, config.persistence)
            while start <= last and hits[start]:
                start += 1
        else:
            start += 1
    return onsets
