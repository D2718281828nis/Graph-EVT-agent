"""Evaluation orchestration that routes each input by its dimensionality.

Push any mix of 1-D and n-D series, optionally with ground truth. The
orchestrator runs the pipeline on each case, follows the planner's route, and
scores only what the route can support:

* **1-D** – detection only: hit/miss, false or early alarm, detection delay; with a
  :class:`~graph_evt_agent.onset.DFAOnsetConfig` in the pipeline also the onset error
  ``onset_time − event_time``, the alarm delay ``τ_r − event_time`` and per-rule alarm rates;
* **n-D** – detection plus localization of the true source for the
  transparent ranker and, when the pipeline has a fitted process model, the
  GNN and GAT.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .pipeline import GraphEVTPipeline
from .progress import Progress, ProgressCallback
from .training import METHODS

OUTCOMES = ("hit", "miss", "early_alarm", "false_alarm", "correct_rejection", "unlabelled")
ONSET_TOLERANCES = (8, 16)


@dataclass(frozen=True)
class EvaluationCase:
    """One input with optional truth: onset index and source (index or name)."""

    values: Any
    event_time: int | None = None
    source: int | str | None = None
    case_id: str | None = None
    has_truth: bool = True

    @classmethod
    def from_synthetic(cls, episode: Any, case_id: str | None = None) -> "EvaluationCase":
        """Wrap a :class:`~graph_evt_agent.synthetic.SyntheticEpisode`."""
        return cls(episode.as_input(), episode.event_time, episode.source, case_id)


@dataclass(frozen=True)
class CaseEvaluation:
    case_id: str
    route: str
    stop_reason: str | None
    outcome: str
    detected_time: int | None
    true_event_time: int | None
    delay: int | None
    true_source: int | None
    ranks: dict[str, int] = field(default_factory=dict)
    predicted: dict[str, int] = field(default_factory=dict)
    result: Any = None
    # Filled only when the pipeline has an ``onset`` config and the route is 1-D.
    onset_time: int | None = None
    onset_error: int | None = None
    alarm_delay: int | None = None
    onset_method: str | None = None
    rule_outcomes: dict[str, str] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        record = {
            "case_id": self.case_id, "route": self.route, "outcome": self.outcome,
            "stop_reason": self.stop_reason, "detected_time": self.detected_time,
            "true_event_time": self.true_event_time, "delay": self.delay,
            "true_source": self.true_source,
        }
        for method in METHODS:
            record[f"{method}_source"] = self.predicted.get(method)
            record[f"{method}_rank"] = self.ranks.get(method)
        if self.rule_outcomes:
            record.update(onset_time=self.onset_time, onset_error=self.onset_error,
                          alarm_delay=self.alarm_delay, onset_method=self.onset_method)
            record.update({f"{rule}_outcome": outcome
                           for rule, outcome in self.rule_outcomes.items()})
        return record


@dataclass(frozen=True)
class EvaluationReport:
    cases: tuple[CaseEvaluation, ...]
    k: int = 3

    def to_records(self) -> list[dict[str, Any]]:
        return [case.as_record() for case in self.cases]

    def summary(self) -> dict[str, dict[str, Any]]:
        """Per-route detection metrics and, for n-D, localization metrics."""
        output: dict[str, dict[str, Any]] = {}
        for route in sorted({case.route for case in self.cases}):
            cases = [case for case in self.cases if case.route == route]
            counts = {outcome: sum(case.outcome == outcome for case in cases)
                      for outcome in OUTCOMES}
            with_event = counts["hit"] + counts["miss"] + counts["early_alarm"]
            without_event = counts["false_alarm"] + counts["correct_rejection"]
            delays = [case.delay for case in cases if case.delay is not None]
            row: dict[str, Any] = {
                "cases": len(cases), **counts,
                "detection_rate": counts["hit"] / with_event if with_event else np.nan,
                "false_alarm_rate": (counts["false_alarm"] / without_event
                                     if without_event else np.nan),
                "mean_delay": float(np.mean(delays)) if delays else np.nan,
                "median_delay": float(np.median(delays)) if delays else np.nan,
            }
            if any(case.rule_outcomes for case in cases):
                row.update(_onset_summary(cases))
            if route == "n-d":
                for method in METHODS:
                    ranks = np.array([case.ranks[method] for case in cases
                                      if method in case.ranks])
                    row[f"{method}_n"] = len(ranks)
                    row[f"{method}_top1"] = float(np.mean(ranks == 1)) if len(ranks) else np.nan
                    row[f"{method}_top{self.k}"] = (float(np.mean(ranks <= self.k))
                                                    if len(ranks) else np.nan)
                    row[f"{method}_mrr"] = float(np.mean(1 / ranks)) if len(ranks) else np.nan
            output[route] = row
        return output


def _onset_summary(cases: list["CaseEvaluation"]) -> dict[str, Any]:
    """|onset error| statistics and early/false-alarm rates for every rule seen."""
    errors = np.abs([case.onset_error for case in cases if case.onset_error is not None])
    delays = [case.alarm_delay for case in cases if case.alarm_delay is not None]
    row: dict[str, Any] = {
        "onset_n": len(errors),
        "mean_abs_onset_error": float(np.mean(errors)) if len(errors) else np.nan,
        "median_abs_onset_error": float(np.median(errors)) if len(errors) else np.nan,
        "mean_alarm_delay": float(np.mean(delays)) if delays else np.nan,
        "median_alarm_delay": float(np.median(delays)) if delays else np.nan,
    }
    with_onset = [case for case in cases if case.true_event_time is not None and case.rule_outcomes]
    for tolerance in ONSET_TOLERANCES:
        row[f"onset_within_{tolerance}"] = (float(np.mean(
            [case.onset_error is not None and abs(case.onset_error) <= tolerance
             for case in with_onset])) if with_onset else np.nan)
    rules = sorted({rule for case in cases for rule in case.rule_outcomes})
    for rule in rules:
        outcomes = [case.rule_outcomes[rule] for case in cases if rule in case.rule_outcomes]
        events = [o for o in outcomes if o in ("hit", "miss", "early_alarm")]
        quiet = [o for o in outcomes if o in ("false_alarm", "correct_rejection")]
        row[f"{rule}_detection_rate"] = (events.count("hit") / len(events)) if events else np.nan
        row[f"{rule}_early_alarm_rate"] = ((events.count("early_alarm") / len(events))
                                           if events else np.nan)
        row[f"{rule}_false_alarm_rate"] = ((quiet.count("false_alarm") / len(quiet))
                                           if quiet else np.nan)
    return row


def _rank(weights: np.ndarray, source: int) -> int:
    return 1 + int(np.sum(weights > weights[source]))


class EvaluationOrchestrator:
    """Run and score a batch of 1-D/n-D cases with one frozen pipeline.

    ``early_tolerance`` samples of alarm before the true onset still count as
    a hit (annotation jitter); earlier alarms are ``early_alarm``.
    """

    def __init__(self, pipeline: GraphEVTPipeline, early_tolerance: int = 0, k: int = 3,
                 verbose: bool | int = False,
                 progress_callback: ProgressCallback | None = None):
        self.pipeline = pipeline
        self.early_tolerance = early_tolerance
        self.k = k
        self.verbose = verbose
        self.progress_callback = progress_callback

    def evaluate_case(self, case: EvaluationCase | Any, case_id: str = "case_0",
                      depth: int = 0) -> CaseEvaluation:
        if not isinstance(case, EvaluationCase):
            case = EvaluationCase(case, case_id=case_id, has_truth=False)
        case_id = case.case_id or case_id
        result = self.pipeline._run_detailed(case.values, self.verbose,
                                             self.progress_callback, depth)
        route = result.plan.route
        detection = result.detection
        detected = detection.time_index if detection.detected else None
        onset = getattr(result, "onset", None)
        if onset is not None:  # the user opted into a combined rule: score its alarm
            detected = onset.alarm_time
        outcome = self._outcome(case, detected)
        delay = int(detected - case.event_time) if outcome == "hit" else None
        onset_fields: dict[str, Any] = {}
        if onset is not None:
            onset_fields = self._onset_fields(case, result)

        true_source = None
        if case.source is not None:
            names = result.input_profile.channel_names
            true_source = names.index(case.source) if isinstance(case.source, str) \
                else int(case.source)
        ranks: dict[str, int] = {}
        predicted: dict[str, int] = {}
        if result.ranking is not None:
            weights = {"heuristic": np.empty(len(result.ranking.node_ids))}
            weights["heuristic"][result.ranking.node_ids] = result.ranking.probabilities
            if result.process is not None:
                weights["gnn"] = result.process.gnn_probabilities
                weights["gat"] = result.process.gat_probabilities
            predicted = {method: int(np.argmax(w)) for method, w in weights.items()}
            if outcome == "hit" and true_source is not None:
                ranks = {method: _rank(w, true_source) for method, w in weights.items()}
        return CaseEvaluation(case_id, route, result.plan.stop_reason, outcome, detected,
                              case.event_time, delay, true_source, ranks, predicted, result,
                              **onset_fields)

    def _outcome(self, case: EvaluationCase, detected: int | None) -> str:
        if not case.has_truth:
            return "unlabelled"
        if case.event_time is None:
            return "false_alarm" if detected is not None else "correct_rejection"
        if detected is None:
            return "miss"
        if detected < case.event_time - self.early_tolerance:
            return "early_alarm"
        return "hit"

    def _onset_fields(self, case: EvaluationCase, result: Any) -> dict[str, Any]:
        """Onset error, alarm delay and the outcome of the amplitude, DFA and combined rule."""
        onset = result.onset
        dfa = onset.detection
        amplitude = result.detection.time_index if result.detection.detected else None
        alarms = {"amplitude": amplitude}
        if dfa is not None:
            # DFA component as used by the rule (Šidák-split level for "either").
            alarms["dfa"] = dfa.dfa_time
            alarms[dfa.rule] = dfa.alarm_time
        truth = case.event_time if case.has_truth else None
        return {
            "onset_time": onset.onset_time,
            "onset_error": (None if truth is None or onset.onset_time is None
                            else int(onset.onset_time - truth)),
            "alarm_delay": (None if truth is None or onset.decision_time is None
                            else int(onset.decision_time - truth)),
            "onset_method": onset.method,
            "rule_outcomes": {rule: self._outcome(case, alarm) for rule, alarm in alarms.items()},
        }

    def evaluate(self, cases: Iterable[EvaluationCase | Any]) -> EvaluationReport:
        """Evaluate every case; raw series without truth are run and described."""
        items = list(cases)
        evaluations = []
        with Progress(len(items), "Evaluating cases", self.verbose,
                      self.progress_callback) as progress:
            for index, case in enumerate(items):
                evaluation = self.evaluate_case(case, f"case_{index}", depth=1)
                evaluations.append(evaluation)
                progress.advance(f"{evaluation.case_id}: {evaluation.route} {evaluation.outcome}")
        return EvaluationReport(tuple(evaluations), self.k)


# ---------------------------------------------------------------------------------------------------- event scoring
def score_events(events: list[tuple[int, int]], onset: int, end: int, background_end: int, margin: int = 60) -> dict[str, Any]:
    """Score the events of one record against one annotated event, all in points.

    * **hit**: an event whose start lies in ``[onset − margin, end]``; ``latency`` = its start − onset;
    * **false events**: events lying wholly in ``[background_end, onset − margin]``;
    * **alarm share**: the share of that interval covered by events; ``span`` is its length.
    An event that started before ``onset − margin`` and is still running is not a hit.
    """
    hits = [e for e in events if onset - margin <= e[0] <= end]
    false = [e for e in events if e[0] >= background_end and e[1] <= onset - margin]
    span = max(onset - margin - background_end, 1)
    covered = sum(max(0, min(e[1], onset - margin) - max(e[0], background_end)) for e in events)
    return {"hit": bool(hits), "latency": int(hits[0][0] - onset) if hits else None, "false_events": len(false),
            "alarm_share": float(covered / span), "span": int(span)}


def chance_hit_probability(false_per_point: float, duration: int, margin: int = 60) -> float:
    """Probability that a random alarm process with the record's false-event rate hits an event of ``duration``."""
    return float(1 - np.exp(-false_per_point * (duration + margin)))


def chance_p(k: int, probabilities: Iterable[float]) -> float:
    """P(at least k hits) for independent hits with the given probabilities (exact convolution)."""
    dist = np.array([1.0])
    for q in probabilities:
        dist = np.convolve(dist, [1 - q, q])
    return float(dist[k:].sum())
