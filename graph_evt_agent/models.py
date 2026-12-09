from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EVTDetection:
    detected: bool
    time_index: int | None
    alarm_threshold: float
    indicator: np.ndarray
    location: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class GraphResult:
    adjacency: np.ndarray
    dependence: np.ndarray
    method: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceRanking:
    node_ids: np.ndarray
    probabilities: np.ndarray
    features: np.ndarray

    @property
    def source(self) -> int:
        return int(self.node_ids[0])


@dataclass(frozen=True)
class GraphProcessPrediction:
    """Learned source scores and an episode-specific process graph."""

    gnn_probabilities: np.ndarray
    gat_probabilities: np.ndarray
    attention: np.ndarray

    @property
    def gnn_source(self) -> int:
        return int(np.argmax(self.gnn_probabilities))

    @property
    def gat_source(self) -> int:
        return int(np.argmax(self.gat_probabilities))


@dataclass(frozen=True)
class PipelinePlan:
    """Deterministic plan/act/observe trace for one pipeline execution."""

    route: str
    baseline_stationary: bool
    initial_actions: tuple[str, ...]
    completed_actions: tuple[str, ...]
    stop_reason: str | None


@dataclass(frozen=True)
class InputProfile:
    kind: str
    n_time: int
    n_channels: int
    channel_names: tuple[str, ...]
    missing_per_channel: np.ndarray
    has_timestamps: bool
    regular_time: bool | None
    sampling_interval: float | None
    actions: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineResult:
    input_profile: InputProfile
    detection: EVTDetection
    graph: GraphResult | None
    ranking: SourceRanking | None
    plan: PipelinePlan | None = None
    process: GraphProcessPrediction | None = None
    onset: "OnsetEstimate | None" = None


@dataclass(frozen=True)
class RollingDFA:
    """Causal trailing-window DFA of a 1-D series (see :func:`~graph_evt_agent.onset.rolling_dfa`).

    Row ``t`` describes the window ``[t − window + 1, t]``; rows before ``first_valid`` are NaN.
    ``statistic`` has one column for ``"fluctuation"``/``"alpha"`` and two
    (``[fluctuation, alpha]``) for ``"both"``.
    """

    scales: tuple[int, ...]
    window: int
    ar_order: int
    kind: str
    first_valid: int
    log_fluctuation: np.ndarray = field(repr=False)
    alpha: np.ndarray = field(repr=False)
    statistic: np.ndarray = field(repr=False)
    innovations: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class DFADetection:
    """Amplitude EVT and DFA-indicator EVT combined by ``rule``.

    ``*_time`` and ``alarm_time`` are run starts ``τ_r − r + 1`` (the convention of
    :attr:`EVTDetection.time_index`); ``decision_time`` is ``τ_r``, the sample at which the
    combined alarm is raised. ``alarm_probabilities`` are the per-detector levels actually used
    (Šidák-split for ``rule="either"``).
    """

    rule: str
    alarm_time: int | None
    decision_time: int | None
    amplitude_time: int | None
    dfa_time: int | None
    amplitude_threshold: float
    dfa_threshold: float
    alarm_probabilities: tuple[float, float]
    amplitude_indicator: np.ndarray = field(repr=False)
    dfa_indicator: np.ndarray = field(repr=False)
    amplitude: EVTDetection = field(repr=False)
    rolling: RollingDFA = field(repr=False)

    @property
    def detected(self) -> bool:
        return self.alarm_time is not None


@dataclass(frozen=True)
class OnsetEstimate:
    """Onset estimate after an alarm (see :func:`~graph_evt_agent.onset.refine_onset`).

    ``method`` is ``"dfa"`` when the contrast peak passed its baseline threshold,
    ``"persistence_correction"`` when it fell back to ``τ_r − r + 1``, and ``"no_alarm"``
    when nothing was detected. ``contrast`` is the standardised curve over ``search_times``.
    """

    alarm_time: int | None
    decision_time: int | None
    onset_time: int | None
    accepted: bool
    peak_contrast: float
    threshold: float
    method: str
    search_times: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, dtype=int))
    contrast: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    detection: DFADetection | None = field(repr=False, default=None)
