"""EVT detection with DFA for 1-D series, and onset refinement after an alarm.

Amplitude EVT (:func:`~graph_evt_agent.evt.detect`) sees only how far a sample is from the
baseline level. Two consequences on one channel:

* **late onset** – the persistence rule needs ``r`` exceedances in a row, so the run start lags
  the true onset ``t*`` by ``Σ_{j≤r}(π₁^{−j} − 1)`` on average (README § 1);
* **texture changes** – an event that changes the *scaling* of the signal more than its
  amplitude is missed or caught late.

This module adds a causal DFA indicator to the 1-D route:

1. :func:`rolling_dfa` – baseline-AR whitening, then DFA-1 in a trailing window of ``w``
   samples, giving ``log F(s)`` per scale, the slope ``α`` and a statistic ``S_t``;
2. :func:`dfa_indicator` – robust z-score ``D_t`` of ``S_t`` against the baseline windows;
3. :func:`detect_dfa` – POT/GPD on ``D_t`` (the same code path as amplitude EVT), combined
   with the amplitude alarm by ``rule``;
4. :func:`refine_onset` – the after-minus-before contrast ``C(τ)`` of the statistic behind the
   alarm, accepted only above a baseline POT/GPD threshold of ``C``; otherwise the
   persistence correction ``τ_r − r + 1``.

Every location, scale, AR coefficient and threshold is estimated on the baseline and frozen.
Detection is causal: ``S_t`` and ``D_t`` depend on samples ``≤ t`` only. Refinement looks at
most ``w`` samples after the alarm. :func:`energy_cusum_onset` is a simple competitor (Page's
CUSUM on AR-innovation energy) kept for benchmarking.
"""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .config import EVTConfig
from .evt import detect, persistent_runs, pot_threshold
from .models import DFADetection, OnsetEstimate, RollingDFA
from .temporal import _ar_innovations

STATISTICS = ("fluctuation", "alpha", "both")
CALIBRATIONS = ("bootstrap", "baseline")
RULES = ("amplitude", "dfa", "either", "both")
# Fewest baseline values a robust location/scale and a POT threshold are fitted on.
MIN_BASELINE_WINDOWS = 20


def _is_int(value: object) -> bool:
    # Config errors are ValueError throughout the package, including wrong types.
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass(frozen=True)
class DFAOnsetConfig:
    """Rolling-DFA detection and onset refinement on the 1-D route.

    * ``scales`` – DFA box lengths ``s`` inside each window;
    * ``window`` – trailing window ``w``; at least ``4 · max(scales)`` so every scale has
      four boxes;
    * ``ar_order`` – baseline AR whitening before DFA (0 = off). Without it smooth
      oscillatory backgrounds saturate DFA at ``α ≈ 2``;
    * ``statistic`` – ``"fluctuation"`` (mean ``log F(s)`` over scales), ``"alpha"`` (DFA
      slope) or ``"both"`` (the larger of the two robust z-scores);
    * ``rule`` – ``"amplitude"``, ``"dfa"``, ``"either"`` (first of the two alarms; the
      false-alarm budget is Šidák-split) or ``"both"`` (both alarms within ``w`` samples);
    * ``tail_quantile`` / ``alarm_probability`` / ``persistence`` – POT/GPD on ``D_t``, as in
      :class:`~graph_evt_agent.config.EVTConfig`;
    * ``lookback`` – how far back from the alarm the onset is searched;
    * ``refine`` – run :func:`refine_onset` after an alarm;
    * ``calibration`` – where the POT/GPD thresholds of ``D_t`` and of the contrast are fitted:
      ``"bootstrap"`` (default) on ``n_bootstrap`` independent windows resampled from the
      baseline AR innovations, or ``"baseline"`` on the overlapping baseline windows themselves.
      Overlapping windows are strongly autocorrelated – a 400-sample baseline holds only about
      ``400 / w`` independent windows – and the baseline fit put the 0.999 threshold so low that
      2.9 % of event-free samples exceeded it (docs/benchmarks/dfa_onset.md);
    * ``n_bootstrap`` / ``random_state`` – size and seed of the bootstrap (deterministic).
    """

    scales: tuple[int, ...] = (4, 8, 16)
    window: int = 64
    ar_order: int = 8
    statistic: Literal["fluctuation", "alpha", "both"] = "fluctuation"
    rule: Literal["amplitude", "dfa", "either", "both"] = "either"
    tail_quantile: float = 0.95
    alarm_probability: float = 0.999
    persistence: int = 3
    lookback: int = 128
    refine: bool = True
    calibration: Literal["bootstrap", "baseline"] = "bootstrap"
    n_bootstrap: int = 2000
    random_state: int = 0

    def __post_init__(self) -> None:
        scales = tuple(self.scales) if isinstance(self.scales, (tuple, list)) else ()
        if not scales or any(not _is_int(s) or s < 4 for s in scales):
            raise ValueError("scales must be a non-empty tuple of integers >= 4")
        if len(set(scales)) != len(scales):
            raise ValueError("scales must be distinct")
        if self.statistic not in STATISTICS:
            raise ValueError(f"statistic must be one of {STATISTICS}")
        if self.statistic != "fluctuation" and len(scales) < 2:
            raise ValueError("statistic 'alpha' or 'both' needs at least two scales")
        if not _is_int(self.window) or self.window < 4 * max(scales):
            raise ValueError("window must be an integer >= 4 * max(scales)")
        if not _is_int(self.ar_order) or self.ar_order < 0:
            raise ValueError("ar_order must be a non-negative integer (0 = no whitening)")
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if not 0.5 < self.tail_quantile < 1:
            raise ValueError("tail_quantile must be between 0.5 and 1")
        if not self.tail_quantile < self.alarm_probability < 1:
            raise ValueError("alarm_probability must exceed tail_quantile")
        if not _is_int(self.persistence) or self.persistence < 1:
            raise ValueError("persistence must be a positive integer")
        if not _is_int(self.lookback) or self.lookback < 0:
            raise ValueError("lookback must be a non-negative integer")
        if self.refine not in (True, False):
            raise ValueError("refine must be True or False")
        if self.calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}")
        if not _is_int(self.n_bootstrap) or self.n_bootstrap < 200:
            raise ValueError("n_bootstrap must be an integer >= 200")
        if not _is_int(self.random_state):
            raise ValueError("random_state must be an integer")

    def min_baseline(self) -> int:
        """Shortest baseline that leaves enough fully-baseline windows (and contrasts)."""
        windows = self.ar_order + self.window - 1 + MIN_BASELINE_WINDOWS
        contrasts = self.ar_order + 2 * self.window + MIN_BASELINE_WINDOWS
        return contrasts if self.refine else windows


def _as_series(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    if data.ndim != 1 or not len(data) or not np.isfinite(data).all():
        raise ValueError("values must be a non-empty finite 1-D series")
    return data


def _box_fluctuation(profiles: np.ndarray, scale: int) -> np.ndarray:
    """DFA-1 ``F(s)`` of every row of ``profiles``: RMS residual after a linear fit per box.

    Vectorised over windows; per window it equals the RMS of
    :func:`graph_evt_agent.graph._detrended_segments` (checked in the tests).
    """
    count = profiles.shape[1] // scale
    boxes = profiles[:, : count * scale].reshape(len(profiles), count, scale)
    x = np.arange(scale, dtype=float) - (scale - 1) / 2
    centred = boxes - boxes.mean(axis=2, keepdims=True)
    slope = centred @ x / (x @ x)
    residuals = centred - slope[..., None] * x
    return np.sqrt(np.mean(residuals ** 2, axis=(1, 2)))


def _window_statistic(windows: np.ndarray, scales: tuple[int, ...], kind: str
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(log F per scale, α, S)`` of every row of a ``[window, sample]`` array."""
    profiles = np.cumsum(windows - windows.mean(axis=1, keepdims=True), axis=1)
    log_fluctuation = np.column_stack([np.log(np.maximum(_box_fluctuation(profiles, s), 1e-12))
                                       for s in scales])
    alpha = np.full(len(windows), np.nan)
    if len(scales) >= 2:
        log_s = np.log(scales)
        centred = log_s - log_s.mean()
        alpha = log_fluctuation @ centred / (centred @ centred)
    fluctuation = log_fluctuation.mean(axis=1)
    columns = {"fluctuation": [fluctuation], "alpha": [alpha], "both": [fluctuation, alpha]}[kind]
    return log_fluctuation, alpha, np.column_stack(columns)


def rolling_dfa(values: np.ndarray, baseline_size: int, config: DFAOnsetConfig) -> RollingDFA:
    """Causal trailing-window DFA of a 1-D series.

    Whitening (``p = ar_order > 0``): AR(p) coefficients ``φ`` are fitted on the baseline only,
    then ``e_t = x_t − φ_0 − Σ_{i≤p} φ_i x_{t−i}`` for ``t ≥ p`` (``e_t = x_t`` if ``p = 0``).

    For every ``t ≥ p + w − 1``, in the window ``[t − w + 1, t]``:

    * profile ``Y_k = Σ_{i≤k} (e_i − ē)``;
    * ``F(s) = sqrt(mean of squared residuals of a linear fit in each of the ⌊w/s⌋
      non-overlapping boxes of length s)``;
    * ``α_t`` = least-squares slope of ``log F(s)`` against ``log s``;
    * ``S_t = mean_s log F(s)`` (``"fluctuation"``), ``α_t`` (``"alpha"``) or both columns.

    ``S_t`` uses samples ``≤ t`` only. Earlier rows are NaN.
    """
    data = _as_series(values)
    if not 0 < baseline_size <= len(data):
        raise ValueError("baseline_size must be in [1, len(values)]")
    if config.ar_order:
        innovations, _ = _ar_innovations(data, baseline_size, config.ar_order)
    else:
        innovations = data.copy()
    offset, window = config.ar_order, config.window
    first_valid = offset + window - 1
    scales = tuple(int(s) for s in config.scales)
    width = 2 if config.statistic == "both" else 1
    log_fluctuation = np.full((len(data), len(scales)), np.nan)
    alpha = np.full(len(data), np.nan)
    statistic = np.full((len(data), width), np.nan)
    if first_valid < len(data):
        windows = np.lib.stride_tricks.sliding_window_view(innovations[offset:], window)
        (log_fluctuation[first_valid:], alpha[first_valid:],
         statistic[first_valid:]) = _window_statistic(windows, scales, config.statistic)
    return RollingDFA(scales, window, config.ar_order, config.statistic, first_valid,
                      log_fluctuation, alpha, statistic, innovations)


def _robust_z(values: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """``max over columns of |v − med_B| / (1.4826 MAD_B)``; NaN rows become 0."""
    location = np.median(baseline, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(baseline - location), axis=0), 1e-9)
    z = np.abs(values - location) / scale
    return np.nan_to_num(z, nan=0.0).max(axis=1)


def _check_baseline(baseline_size: int, config: DFAOnsetConfig) -> None:
    if baseline_size < config.min_baseline():
        raise ValueError(
            f"baseline_size={baseline_size} is too short for this DFAOnsetConfig: need at least "
            f"{config.min_baseline()} (ar_order + {'2·' if config.refine else ''}window + "
            f"{MIN_BASELINE_WINDOWS})")


def dfa_indicator(rolling: RollingDFA, baseline_size: int) -> np.ndarray:
    """Robust z-score of the DFA statistic: ``D_t = |S_t − med_B(S)| / (1.4826 MAD_B(S))``.

    ``med_B`` and ``MAD_B`` use only windows that lie fully inside the baseline (rows
    ``first_valid ≤ t < baseline_size``). With two statistic columns ``D_t`` is the larger z.
    Rows without a full window are 0, so they never alarm.
    """
    baseline = rolling.statistic[rolling.first_valid:baseline_size]
    if len(baseline) < MIN_BASELINE_WINDOWS:
        raise ValueError("too few DFA windows lie fully inside the baseline")
    return _robust_z(rolling.statistic, baseline)


def _bootstrap_statistic(rolling: RollingDFA, baseline_size: int, config: DFAOnsetConfig,
                         blocks: int) -> np.ndarray:
    """Statistic of ``[n_bootstrap, blocks]`` independent windows of resampled baseline innovations.

    Whitened innovations are close to i.i.d., so drawing them with replacement from the baseline
    gives as many independent windows as needed for a tail fit. Deterministic via
    ``random_state``; only baseline samples are used.
    """
    pool = rolling.innovations[rolling.ar_order:baseline_size]
    rng = np.random.default_rng(config.random_state)
    draws = pool[rng.integers(0, len(pool), (config.n_bootstrap * blocks, rolling.window))]
    _, _, statistic = _window_statistic(draws, rolling.scales, rolling.kind)
    return statistic.reshape(config.n_bootstrap, blocks, -1)


def _dfa_threshold(rolling: RollingDFA, indicator: np.ndarray, baseline_size: int,
                   config: DFAOnsetConfig, level: float) -> float:
    """POT/GPD threshold of ``D_t`` from the baseline windows or from the bootstrap windows."""
    if config.calibration == "baseline":
        reference = indicator[rolling.first_valid:baseline_size]
    else:
        surrogate = _bootstrap_statistic(rolling, baseline_size, config, 1)[:, 0]
        reference = _robust_z(surrogate, rolling.statistic[rolling.first_valid:baseline_size])
    return pot_threshold(reference, config.tail_quantile, level)


def _first_pair(starts_a: np.ndarray, lag_a: int, starts_b: np.ndarray, lag_b: int,
                tolerance: int) -> tuple[int, int] | None:
    """Earliest ``(run start, decision)`` at which runs of both detectors have completed within
    ``tolerance`` samples of each other."""
    if not len(starts_a) or not len(starts_b):
        return None
    best = None
    decisions_b = starts_b + lag_b
    for start_a in starts_a:
        decision_a = start_a + lag_a
        if best is not None and decision_a >= best[1]:
            break  # later amplitude runs cannot decide earlier
        index = np.searchsorted(decisions_b, decision_a - tolerance)
        if index == len(decisions_b) or decisions_b[index] > decision_a + tolerance:
            continue
        decision = max(decision_a, int(decisions_b[index]))
        if best is None or decision < best[1]:
            best = (int(min(start_a, starts_b[index])), decision)
    return best


def detect_dfa(values: np.ndarray, evt: EVTConfig, config: DFAOnsetConfig) -> DFADetection:
    """Amplitude EVT plus POT/GPD on the DFA indicator, combined by ``config.rule``.

    The DFA threshold is ``q_D = u_D + GPD⁻¹((γ − q) / (1 − q))``, fitted by the same function as
    amplitude EVT (:func:`~graph_evt_agent.evt.pot_threshold`) on ``D`` of independent bootstrap
    windows of the baseline innovations (``calibration="bootstrap"``) or on the baseline ``D_t``
    (``"baseline"``); a DFA alarm is the first post-baseline run of ``persistence`` values ``D_t > q_D``.

    Rules (``a``, ``d`` = amplitude and DFA run starts, decided at ``a + r_a − 1``, ``d + r_d − 1``):

    * ``"amplitude"`` / ``"dfa"`` – one detector at its own ``γ``;
    * ``"either"`` – the first decision of the two. Each detector runs at the Šidák level
      ``γ_each = γ^{1/2}``, so the per-sample probability that neither exceeds is ``γ`` when the
      two indicators are independent (an approximation: both see the same samples);
    * ``"both"`` – the first time both detectors have decided within ``window`` samples of each
      other, each at its own ``γ`` (an AND is already more conservative than either detector).

    ``alarm_time`` is the run start of the deciding detector (``"both"``: the earlier of the two).
    """
    data = _as_series(values)
    baseline = evt.baseline_size
    if baseline >= len(data):
        raise ValueError("baseline_size must leave post-baseline observations")
    _check_baseline(baseline, config)
    levels = (evt.alarm_probability, config.alarm_probability)
    if config.rule == "either":
        levels = (float(np.sqrt(levels[0])), float(np.sqrt(levels[1])))
    amplitude_config = evt if levels[0] == evt.alarm_probability else replace(
        evt, alarm_probability=levels[0])
    amplitude = detect(data, amplitude_config)

    rolling = rolling_dfa(data, baseline, config)
    indicator = dfa_indicator(rolling, baseline)
    threshold = _dfa_threshold(rolling, indicator, baseline, config, levels[1])
    amplitude_runs = persistent_runs(amplitude.indicator > amplitude.alarm_threshold, baseline,
                                     evt.persistence)
    dfa_runs = persistent_runs(indicator > threshold, baseline, config.persistence)
    amplitude_time = int(amplitude_runs[0]) if len(amplitude_runs) else None
    dfa_time = int(dfa_runs[0]) if len(dfa_runs) else None
    candidates = []
    if amplitude_time is not None and config.rule in ("amplitude", "either"):
        candidates.append((amplitude_time + evt.persistence - 1, amplitude_time))
    if dfa_time is not None and config.rule in ("dfa", "either"):
        candidates.append((dfa_time + config.persistence - 1, dfa_time))
    alarm = decision = None
    if candidates:
        decision, alarm = min(candidates)
    elif config.rule == "both":
        pair = _first_pair(amplitude_runs, evt.persistence - 1, dfa_runs,
                           config.persistence - 1, config.window)
        if pair is not None:
            alarm, decision = pair
    return DFADetection(config.rule, alarm, decision, amplitude_time, dfa_time,
                        amplitude.alarm_threshold, threshold, levels, amplitude.indicator,
                        indicator, amplitude, rolling)


def _contrast(statistic: np.ndarray, taus: np.ndarray, window: int) -> np.ndarray:
    """``C(τ) = S_{τ+w−1} − S_{τ−1}``: statistic of ``[τ, τ+w)`` minus that of ``[τ−w, τ)``."""
    return statistic[taus + window - 1] - statistic[taus - 1]


def refine_onset(values: np.ndarray, detection: DFADetection, evt: EVTConfig,
                 config: DFAOnsetConfig) -> OnsetEstimate:
    """Estimate the onset behind an alarm from the change of the DFA statistic.

    With ``S`` the rolling statistic and ``w`` the window, for ``τ`` behind the alarm

    ``C(τ) = S̄_[τ, τ+w) − S̄_[τ−w, τ)``, the statistic of the ``w`` samples after ``τ`` minus that
    of the ``w`` samples before (``= S_{τ+w−1} − S_{τ−1}``), robust-standardised as
    ``C̃(τ) = |C(τ) − med_B C| / (1.4826 MAD_B C)`` over the contrasts whose two blocks lie in
    the baseline. ``t̂ = argmax_τ C̃(τ)`` over
    ``τ ∈ [max(T_b, τ_r − L), min(τ_r − r + 1, T − w)]``: the onset is searched behind the alarm
    and not after the first persistent exceedance. ``t̂`` is accepted if ``C̃(t̂)`` exceeds the
    POT/GPD threshold of ``C̃`` (``tail_quantile``, ``alarm_probability`` of ``config``) fitted
    on bootstrap pairs of independent baseline-innovation windows (``calibration="bootstrap"``)
    or on the baseline contrasts (``"baseline"``); otherwise ``t̂ = τ_r − r + 1`` (the run start, ``detection.alarm_time``).

    Uses at most ``w − 1`` samples after the alarm decision ``τ_r``.
    """
    if not detection.detected:
        return OnsetEstimate(None, None, None, False, float("nan"), float("nan"), "no_alarm",
                             detection=detection)
    fallback = OnsetEstimate(detection.alarm_time, detection.decision_time,
                             detection.alarm_time, False, float("nan"), float("nan"),
                             "persistence_correction", detection=detection)
    if not config.refine:
        return fallback
    data = _as_series(values)
    baseline, window = evt.baseline_size, config.window
    _check_baseline(baseline, config)
    rolling = detection.rolling
    if rolling.window != window or len(rolling.statistic) != len(data):
        raise ValueError("detection was computed with a different window or series")
    statistic = rolling.statistic
    base_taus = np.arange(rolling.first_valid + 1, baseline - window + 1)
    base_contrast = _contrast(statistic, base_taus, window)
    if config.calibration == "baseline":
        reference = _robust_z(base_contrast, base_contrast)
    else:
        pairs = _bootstrap_statistic(rolling, baseline, config, 2)
        reference = _robust_z(pairs[:, 1] - pairs[:, 0], base_contrast)
    threshold = pot_threshold(reference, config.tail_quantile, config.alarm_probability)

    low = max(baseline, detection.decision_time - config.lookback)
    high = min(detection.alarm_time, len(data) - window)
    if high < low:
        return replace(fallback, threshold=threshold)
    taus = np.arange(low, high + 1)
    contrast = _robust_z(_contrast(statistic, taus, window), base_contrast)
    best = int(np.argmax(contrast))
    peak = float(contrast[best])
    accepted = peak > threshold
    return OnsetEstimate(detection.alarm_time, detection.decision_time,
                         int(taus[best]) if accepted else detection.alarm_time, accepted,
                         peak, threshold, "dfa" if accepted else "persistence_correction",
                         taus, contrast, detection)


def energy_cusum_onset(values: np.ndarray, baseline_size: int, alarm_time: int,
                       decision_time: int, *, lookback: int = 128, ar_order: int = 8,
                       drift: float = 0.5) -> int:
    """Competitor refinement: Page's CUSUM on baseline-AR innovation energy.

    ``y_t = e_t² / σ²_B − (1 + k)`` with ``σ²_B`` the baseline innovation variance and drift
    ``k``; ``G_t = max(0, G_{t−1} + y_t)`` from ``max(T_b, τ_r − L)`` to the run start
    ``τ_r − r + 1``. The onset is the sample after the last reset ``G_t = 0``; if ``G`` ends at 0
    there is no energy evidence and the run start is returned. A plain variance-change
    detector, used to check whether DFA adds anything beyond energy.
    """
    data = _as_series(values)
    if ar_order:
        innovations, _ = _ar_innovations(data, baseline_size, ar_order)
    else:
        innovations = data - np.median(data[:baseline_size])
    variance = max(float(np.var(innovations[ar_order:baseline_size])), 1e-12)
    start = max(baseline_size, decision_time - lookback)
    if alarm_time < start:
        return int(alarm_time)
    excess = innovations[start:alarm_time + 1] ** 2 / variance - (1 + drift)
    cusum, last_zero = 0.0, start - 1
    for offset, value in enumerate(excess):
        cusum = max(0.0, cusum + value)
        if cusum == 0.0:
            last_zero = start + offset
    if cusum == 0.0:
        return int(alarm_time)
    return int(last_zero + 1)
