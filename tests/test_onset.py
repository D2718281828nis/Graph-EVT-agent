"""DFA-based 1-D detection and onset refinement (graph_evt_agent.onset)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graph_evt_agent import (
    DFAOnsetConfig,
    EvaluationCase,
    EvaluationOrchestrator,
    EVTConfig,
    GraphEVTPipeline,
    detect_dfa,
    dfa_indicator,
    energy_cusum_onset,
    refine_onset,
    rolling_dfa,
)
from graph_evt_agent.agents import EVTAgentTeam
from graph_evt_agent.evt import detect
from graph_evt_agent.graph import _detrended_segments
from graph_evt_agent.onset import _box_fluctuation
from graph_evt_agent.synthetic import (
    fractional_gaussian_noise,
    make_hurst_burst_episode,
    make_univariate_episode,
)
from graph_evt_agent.temporal import _dfa_exponent

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from make_reference_v010 import flatten, reference_cases

SANITY = DFAOnsetConfig(scales=(8, 16, 32, 64, 128), window=1024, ar_order=0, statistic="both",
                        refine=False)
EVT = EVTConfig(400, top_k=1, persistence=3)


def _alpha(values: np.ndarray) -> float:
    rolling = rolling_dfa(values, len(values), SANITY)
    return float(rolling.alpha[-1])


# 1. DFA sanity -------------------------------------------------------------------------------

# One 1024-sample window has sd(α) ≈ 0.04 (white noise) to 0.07 (random walk), so each check
# averages eight windows; the tolerance ±0.1 applies to that mean.
SEEDS = range(8)


def test_alpha_of_white_noise_and_random_walk():
    noise = [np.random.default_rng(seed).normal(size=1024) for seed in SEEDS]
    assert abs(np.mean([_alpha(x) for x in noise]) - 0.5) <= 0.1
    assert abs(np.mean([_alpha(np.cumsum(x)) for x in noise]) - 1.5) <= 0.1


@pytest.mark.parametrize("hurst", [0.3, 0.7])
def test_alpha_of_fractional_gaussian_noise_is_hurst(hurst):
    alphas = [_alpha(fractional_gaussian_noise(1024, hurst, np.random.default_rng(seed)))
              for seed in SEEDS]
    assert abs(np.mean(alphas) - hurst) <= 0.1


def test_vectorised_fluctuation_matches_graph_helper_and_temporal_exponent():
    rng = np.random.default_rng(5)
    segment = rng.normal(size=256)
    profile = np.cumsum(segment - segment.mean())
    for scale in (4, 16, 64):
        reference = np.sqrt(np.mean(_detrended_segments(profile, scale) ** 2))
        assert np.isclose(_box_fluctuation(profile[None, :], scale)[0], reference)
    config = DFAOnsetConfig(scales=(4, 8, 16, 32, 64), window=256, ar_order=0,
                            statistic="alpha", refine=False)
    assert np.isclose(rolling_dfa(segment, 256, config).alpha[-1], _dfa_exponent(segment))


def test_rolling_dfa_shapes_and_columns():
    series = make_hurst_burst_episode(seed=0).values
    for statistic, width in (("fluctuation", 1), ("alpha", 1), ("both", 2)):
        rolling = rolling_dfa(series, 400, DFAOnsetConfig(statistic=statistic))
        assert rolling.statistic.shape == (len(series), width)
        assert rolling.log_fluctuation.shape == (len(series), 3)
        assert rolling.first_valid == 8 + 64 - 1
        assert np.isnan(rolling.statistic[: rolling.first_valid]).all()
        assert np.isfinite(rolling.statistic[rolling.first_valid:]).all()


def test_whitening_removes_oscillatory_saturation():
    """A smooth sum of sines pushes raw DFA towards α ≈ 2 at small scales; baseline-AR
    whitening brings it back to the white-noise value ≈ 0.5."""
    time = np.arange(640)
    smooth = (np.sin(2 * np.pi * time / 50) + 0.6 * np.sin(2 * np.pi * time / 23 + 1)
              + 0.4 * np.sin(2 * np.pi * time / 11 + 2)
              + 0.1 * np.random.default_rng(1).normal(size=640))
    raw = rolling_dfa(smooth, 400, DFAOnsetConfig(ar_order=0, statistic="alpha"))
    white = rolling_dfa(smooth, 400, DFAOnsetConfig(statistic="alpha"))
    assert np.nanmedian(raw.alpha) > 1.5
    assert abs(np.nanmedian(white.alpha) - 0.5) < 0.15


# 2. Causality and 3. leakage -------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["dfa", "either", "both"])
def test_detection_is_causal(rule):
    config = DFAOnsetConfig(rule=rule)
    episode = make_hurst_burst_episode(seed=4, magnitude=3)
    values = episode.values[:, 0]
    reference = detect_dfa(values, EVT, config)
    rng = np.random.default_rng(0)
    for t in (400, 430, 470, 520, 600):
        changed = values.copy()
        changed[t + 1:] = rng.normal(0, 5, len(values) - t - 1)
        other = detect_dfa(changed, EVT, config)
        assert np.array_equal(reference.rolling.statistic[: t + 1],
                              other.rolling.statistic[: t + 1], equal_nan=True)
        assert np.array_equal(reference.dfa_indicator[: t + 1], other.dfa_indicator[: t + 1])
        assert reference.dfa_threshold == other.dfa_threshold
        # The alarm decision known at time t is the same.
        known = reference.decision_time is not None and reference.decision_time <= t
        assert known == (other.decision_time is not None and other.decision_time <= t)
        if known:
            assert (other.alarm_time, other.decision_time) == (reference.alarm_time,
                                                              reference.decision_time)


@pytest.mark.parametrize("calibration", ["bootstrap", "baseline"])
def test_thresholds_do_not_see_post_baseline_samples(calibration):
    config = DFAOnsetConfig(calibration=calibration)
    first = make_hurst_burst_episode(seed=2, magnitude=3).values[:, 0]
    second = first.copy()
    second[400:] = make_hurst_burst_episode(seed=9, magnitude=4, delta_hurst=0.2).values[400:, 0]
    one, two = (detect_dfa(x, EVT, config) for x in (first, second))
    assert one.detected and two.detected
    assert one.amplitude_threshold == two.amplitude_threshold
    assert one.dfa_threshold == two.dfa_threshold
    assert np.array_equal(one.dfa_indicator[:400], two.dfa_indicator[:400])
    onset_one = refine_onset(first, one, EVT, config)
    onset_two = refine_onset(second, two, EVT, config)
    assert onset_one.threshold == onset_two.threshold


def test_refinement_uses_at_most_window_samples_after_the_alarm():
    config = DFAOnsetConfig()
    values = make_hurst_burst_episode(seed=6, magnitude=3).values[:, 0]
    detection = detect_dfa(values, EVT, config)
    onset = refine_onset(values, detection, EVT, config)
    horizon = detection.decision_time + config.window
    changed = values.copy()
    changed[horizon:] = 50.0
    again = refine_onset(changed, detect_dfa(changed, EVT, config), EVT, config)
    assert (again.onset_time, again.accepted, again.peak_contrast) == (
        onset.onset_time, onset.accepted, onset.peak_contrast)


# 4. Backward compatibility ----------------------------------------------------------------------

REFERENCE = np.load(Path(__file__).resolve().parent / "fixtures" / "reference_v010.npz")


def _assert_matches_reference(name, result):
    for key, value in flatten(result).items():
        stored = REFERENCE[f"{name}/{key}"]
        assert stored.dtype == np.asarray(value).dtype, (name, key)
        assert np.array_equal(stored, value), (name, key)


@pytest.mark.parametrize("case", reference_cases(), ids=lambda case: case[0])
def test_onset_none_is_bitwise_identical_to_v010(case):
    name, pipeline, values = case
    result = pipeline.run_detailed(values)
    assert result.onset is None
    _assert_matches_reference(name, result)


@pytest.mark.parametrize("case", [c for c in reference_cases() if c[0].startswith("nd")],
                         ids=lambda case: case[0])
def test_onset_config_leaves_the_nd_route_bitwise_identical(case):
    name, pipeline, values = case
    with_onset = GraphEVTPipeline(pipeline.evt_config, pipeline.graph_config,
                                  onset=DFAOnsetConfig(window=32, scales=(4, 8)))
    result = with_onset.run_detailed(values)
    assert result.onset is None
    _assert_matches_reference(name, result)


def test_one_dimensional_amplitude_detection_is_unchanged_with_onset():
    name, pipeline, values = next(c for c in reference_cases() if c[0] == "1d_episode_0")
    result = GraphEVTPipeline(pipeline.evt_config, onset=DFAOnsetConfig()).run_detailed(values)
    stored = REFERENCE[f"{name}/indicator"]
    assert np.array_equal(result.detection.indicator, stored)
    assert result.detection.time_index == int(REFERENCE[f"{name}/time_index"])


# 5. False alarms ----------------------------------------------------------------------------------

# Documented in docs/benchmarks/dfa_onset.md: with bootstrap calibration the per-sample
# exceedance rate of D_t stays within this factor of the nominal 1 − γ. The indicator is built
# from overlapping windows, so exceedances cluster and the independent ARL₀ formula does not hold.
FALSE_ALARM_FACTOR = 5.0
SERIES_FALSE_ALARM_LIMIT = 0.08  # any DFA alarm, r = 3, 240 post-baseline samples


def _event_free(background, seeds):
    for seed in seeds:
        yield make_hurst_burst_episode(magnitude=0, background=background,
                                       seed=70_000 + seed).values[:, 0]


@pytest.mark.parametrize("background", ["white", "ar1"])
def test_dfa_false_alarm_rate_is_measured_and_bounded(background):
    config = DFAOnsetConfig(rule="dfa", refine=False)
    exceed, alarms, samples = 0, 0, 0
    series = list(_event_free(background, range(200)))
    for values in series:
        detection = detect_dfa(values, EVT, config)
        post = detection.dfa_indicator[400:]
        exceed += int(np.sum(post > detection.dfa_threshold))
        samples += len(post)
        alarms += detection.detected
    nominal = 1 - config.alarm_probability
    per_sample = exceed / samples
    assert per_sample <= FALSE_ALARM_FACTOR * nominal, per_sample
    assert alarms / len(series) <= SERIES_FALSE_ALARM_LIMIT


def test_baseline_calibration_underestimates_the_threshold():
    """Why bootstrap is the default: on overlapping baseline windows the 0.999 threshold is far
    too low (measured ~0.03 per-sample exceedance on event-free white noise)."""
    config = DFAOnsetConfig(rule="dfa", refine=False, calibration="baseline")
    exceed = samples = 0
    for values in _event_free("white", range(100)):
        detection = detect_dfa(values, EVT, config)
        exceed += int(np.sum(detection.dfa_indicator[400:] > detection.dfa_threshold))
        samples += len(values) - 400
    assert exceed / samples > 10 * (1 - config.alarm_probability)


def test_sidak_split_uses_square_root_levels():
    values = make_hurst_burst_episode(seed=0).values[:, 0]
    either = detect_dfa(values, EVT, DFAOnsetConfig(rule="either"))
    assert np.allclose(either.alarm_probabilities, (0.999 ** 0.5, 0.999 ** 0.5))
    single = detect_dfa(values, EVT, DFAOnsetConfig(rule="dfa"))
    assert single.alarm_probabilities == (0.999, 0.999)
    assert either.dfa_threshold > single.dfa_threshold  # γ^{1/2} > γ: each detector is stricter
    assert single.amplitude_threshold == detect(values, EVT).alarm_threshold


# 6. Acceptance on synthetic data with a known onset ----------------------------------------------

def _scores(make, seeds, config=None, evt=EVT, **kwargs):
    config = config or DFAOnsetConfig()
    rows = []
    for seed in seeds:
        episode = make(seed=seed, **kwargs)
        values, truth = episode.values[:, 0], episode.event_time
        detection = detect_dfa(values, evt, config)
        onset = refine_onset(values, detection, evt, config)
        rows.append((truth, detection.amplitude_time, detection.alarm_time, onset.onset_time))
    return rows


def _detection_rate(rows, column):
    return np.mean([row[column] is not None for row in rows])


def _median_error(rows, column):
    errors = [abs(row[column] - row[0]) for row in rows if row[column] is not None]
    return float(np.median(errors)) if errors else np.inf


def test_texture_burst_is_found_by_dfa_and_onset_moves_closer():
    """Favourable: a 2σ Hurst burst (ΔH = 0.4) on a periodic background. Amplitude EVT mostly
    misses it or is late; the DFA alarm finds it and refinement moves the onset towards t*."""
    rows = _scores(make_hurst_burst_episode, range(40), magnitude=2.0, delta_hurst=0.4)
    assert _detection_rate(rows, 1) < 0.6
    assert _detection_rate(rows, 2) > 0.85
    assert _median_error(rows, 3) < 0.5 * _median_error(rows, 2)
    assert _median_error(rows, 3) < _median_error(rows, 1)


def test_late_amplitude_alarm_with_large_persistence_is_refined():
    """Favourable: r = 3 on a 4σ burst. The amplitude run start is late; refinement is closer."""
    evt = replace(EVT, persistence=3)
    rows = _scores(make_hurst_burst_episode, range(40), evt=evt, magnitude=4.0,
                   delta_hurst=0.2, background="white")
    assert _detection_rate(rows, 1) > 0.8
    assert _median_error(rows, 3) < _median_error(rows, 1)


def test_short_amplitude_pulse_is_not_helped_by_dfa():
    """Unfavourable: an 8σ, 25-sample pulse. Amplitude EVT already finds the onset; the contrast
    is flat over every τ whose post-window still holds the whole pulse, so refinement drifts
    early and is worse than the persistence correction."""
    rows = _scores(make_univariate_episode, range(40))
    assert _detection_rate(rows, 1) == 1.0
    assert _median_error(rows, 1) <= 1
    assert _median_error(rows, 3) > _median_error(rows, 1)


def test_weak_burst_is_missed_by_both():
    """Unfavourable: a 0.5σ burst with unchanged H is below what either detector can see."""
    rows = _scores(make_hurst_burst_episode, range(40), magnitude=0.5, delta_hurst=0.0)
    assert _detection_rate(rows, 1) < 0.15
    assert _detection_rate(rows, 2) < 0.3


def test_energy_cusum_competitor_returns_an_index_behind_the_alarm():
    values = make_hurst_burst_episode(seed=3, magnitude=3).values[:, 0]
    detection = detect_dfa(values, EVT, DFAOnsetConfig())
    estimate = energy_cusum_onset(values, 400, detection.alarm_time, detection.decision_time)
    assert 400 <= estimate <= detection.alarm_time


# Rules, fallback and pipeline integration ----------------------------------------------------------

def test_rules_combine_amplitude_and_dfa_alarms():
    values = make_hurst_burst_episode(seed=1, magnitude=4, delta_hurst=0.2).values[:, 0]
    by_rule = {rule: detect_dfa(values, EVT, DFAOnsetConfig(rule=rule))
               for rule in ("amplitude", "dfa", "either", "both")}
    assert by_rule["amplitude"].alarm_time == by_rule["amplitude"].amplitude_time
    assert by_rule["dfa"].alarm_time == by_rule["dfa"].dfa_time
    either, both = by_rule["either"], by_rule["both"]
    decisions = [t + 2 for t in (either.amplitude_time, either.dfa_time) if t is not None]
    assert either.decision_time == min(decisions)
    assert both.decision_time >= max(by_rule["amplitude"].decision_time,
                                     by_rule["dfa"].decision_time)


def test_both_rule_needs_both_detectors():
    values = make_univariate_episode(seed=0, amplitude=0).values[:, 0]
    assert not detect_dfa(values, EVT, DFAOnsetConfig(rule="both")).detected


def test_refine_false_and_no_alarm_fallbacks():
    values = make_hurst_burst_episode(seed=1, magnitude=3).values[:, 0]
    config = DFAOnsetConfig(refine=False)
    detection = detect_dfa(values, EVT, config)
    onset = refine_onset(values, detection, EVT, config)
    assert onset.method == "persistence_correction" and not onset.accepted
    assert onset.onset_time == detection.alarm_time
    quiet = make_univariate_episode(seed=0, amplitude=0).values[:, 0]
    none = refine_onset(quiet, detect_dfa(quiet, EVT, DFAOnsetConfig(rule="both")), EVT,
                        DFAOnsetConfig(rule="both"))
    assert none.method == "no_alarm" and none.onset_time is None


def test_unaccepted_contrast_falls_back_to_persistence_correction():
    values = make_hurst_burst_episode(seed=1, magnitude=3).values[:, 0]
    strict = DFAOnsetConfig(alarm_probability=0.999999999)
    detection = detect_dfa(values, EVT, strict)
    onset = refine_onset(values, detection, EVT, strict)
    if not onset.accepted:
        assert onset.method == "persistence_correction"
        assert onset.onset_time == detection.alarm_time
    assert onset.peak_contrast == pytest.approx(onset.contrast.max())


def test_pipeline_plan_and_result_with_onset():
    episode = make_hurst_burst_episode(seed=3)
    result = GraphEVTPipeline(EVTConfig(400), onset=DFAOnsetConfig()).run_detailed(episode.values)
    assert result.plan.initial_actions[-2:] == ("detect_dfa", "refine_onset")
    assert result.plan.completed_actions[-2:] == ("detect_dfa", "refine_onset")
    assert result.plan.stop_reason == "single_channel_cannot_localize"
    assert result.graph is None and result.ranking is None
    assert result.onset.method in ("dfa", "persistence_correction")
    quiet = make_univariate_episode(seed=0, amplitude=0).values
    stopped = GraphEVTPipeline(EVTConfig(400), onset=DFAOnsetConfig(rule="both")).run_detailed(quiet)
    assert stopped.plan.stop_reason == "no_evt_detected"
    assert stopped.plan.completed_actions[-1] == "detect_dfa"
    assert stopped.onset.method == "no_alarm"


def test_pipeline_rejects_short_baseline_and_wrong_type():
    with pytest.raises(ValueError, match="too short"):
        GraphEVTPipeline(EVTConfig(100), onset=DFAOnsetConfig())
    with pytest.raises(TypeError):
        GraphEVTPipeline(EVTConfig(400), onset={"window": 64})
    with pytest.raises(ValueError, match="too short"):
        detect_dfa(np.zeros(300) + np.arange(300) % 7, EVTConfig(100), DFAOnsetConfig())


def test_dfa_indicator_uses_only_full_baseline_windows():
    values = make_hurst_burst_episode(seed=0).values[:, 0]
    rolling = rolling_dfa(values, 400, DFAOnsetConfig())
    indicator = dfa_indicator(rolling, 400)
    assert np.all(indicator[: rolling.first_valid] == 0)
    base = rolling.statistic[rolling.first_valid:400, 0]
    z = np.abs(base - np.median(base)) / (1.4826 * np.median(np.abs(base - np.median(base))))
    assert np.allclose(indicator[rolling.first_valid:400], z)


class _Client:
    def __init__(self):
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(system + user)
        return "ok"


def test_agents_accept_the_onset_field():
    episode = make_hurst_burst_episode(seed=3)
    team = EVTAgentTeam(GraphEVTPipeline(EVTConfig(400), onset=DFAOnsetConfig()), _Client())
    report = team.run(episode.values[:, 0])
    assert report.result["onset"]["method"] in ("dfa", "persistence_correction")
    assert "onset_time" in report.pipeline_verdict
    assert report.pipeline_verdict["event_detected"] is True
    assert any('"onset"' in prompt for prompt in team.client.prompts)
    plain = EVTAgentTeam(GraphEVTPipeline(EVTConfig(400)), _Client()).run(episode.values[:, 0])
    assert "onset_time" not in plain.pipeline_verdict


def test_evaluation_adds_onset_error_and_rule_rates():
    pipeline = GraphEVTPipeline(EVTConfig(400), onset=DFAOnsetConfig())
    cases = [EvaluationCase.from_synthetic(make_hurst_burst_episode(seed=s)) for s in range(4)]
    cases += [EvaluationCase(make_hurst_burst_episode(seed=10 + s, magnitude=0).values, None)
              for s in range(3)]
    report = EvaluationOrchestrator(pipeline).evaluate(cases)
    first = report.cases[0]
    assert first.onset_error == first.onset_time - first.true_event_time
    assert first.alarm_delay == first.result.onset.decision_time - first.true_event_time
    assert set(first.rule_outcomes) == {"amplitude", "dfa", "either"}
    row = report.summary()["1-d"]
    for key in ("mean_abs_onset_error", "median_abs_onset_error", "onset_within_8",
                "onset_within_16", "either_early_alarm_rate", "either_false_alarm_rate",
                "amplitude_false_alarm_rate", "dfa_detection_rate"):
        assert key in row
    assert "onset_error" in report.to_records()[0]


def test_evaluation_without_onset_keeps_v010_records():
    pipeline = GraphEVTPipeline(EVTConfig(400))
    report = EvaluationOrchestrator(pipeline).evaluate(
        [EvaluationCase.from_synthetic(make_univariate_episode(seed=0))])
    assert "onset_error" not in report.to_records()[0]
    assert "mean_abs_onset_error" not in report.summary()["1-d"]


# 7. Validation ------------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, message", [
    ({"scales": ()}, "scales"),
    ({"scales": (2, 8)}, "scales"),
    ({"scales": (4.5, 8)}, "scales"),
    ({"scales": (8, 8)}, "distinct"),
    ({"scales": (8,), "statistic": "alpha"}, "two scales"),
    ({"window": 32}, "window"),
    ({"window": 64.0}, "window"),
    ({"ar_order": -1}, "ar_order"),
    ({"statistic": "variance"}, "statistic"),
    ({"rule": "any"}, "rule"),
    ({"tail_quantile": 0.4}, "tail_quantile"),
    ({"tail_quantile": 1.0}, "tail_quantile"),
    ({"alarm_probability": 0.9}, "alarm_probability"),
    ({"alarm_probability": 1.0}, "alarm_probability"),
    ({"persistence": 0}, "persistence"),
    ({"lookback": -1}, "lookback"),
    ({"refine": "yes"}, "refine"),
    ({"calibration": "surrogate"}, "calibration"),
    ({"n_bootstrap": 10}, "n_bootstrap"),
    ({"random_state": 1.5}, "random_state"),
])
def test_config_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DFAOnsetConfig(**kwargs)


def test_single_scale_fluctuation_is_allowed():
    assert DFAOnsetConfig(scales=(8,), window=32).statistic == "fluctuation"
