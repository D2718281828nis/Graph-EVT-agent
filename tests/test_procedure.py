"""The procedure agent: frozen specs, presets, the legacy preset, the LLM advisor and number checks."""
import json

import numpy as np
import pytest

from graph_evt_agent import (
    EVTConfig,
    GraphConfig,
    GraphEVTPipeline,
    ProcedureAgent,
    ProcedureSpec,
    SpecAdvisor,
    Step,
)
from graph_evt_agent.agents import verify_numbers
from graph_evt_agent.presets import brain_scalp_eeg, engine_cmapss, market_sp500
from graph_evt_agent.synthetic import make_propagation_episode
from graph_evt_agent.tools import default_registry


def small_spec(gamma=0.99):
    return ProcedureSpec("demo", (
        Step("data.range", "bg", params={"stop": 400}),
        Step("scale.robust_z", "z", ("x", "bg"), params={"sided": "two"}),
        Step("aggregate.over_units", "ind", ("z",), params={"how": "top_k", "k": 3}),
        Step("threshold.gev_block", "gev", inputs={"series": "ind"}, params={"background": 400, "block": 10,
                                                                              "gamma": gamma, "sidak": False}),
        Step("events.any_above", "over", inputs={"series": {"ind": "ind"}, "thresholds": {"ind": "gev.thresholds.series"}}),
        Step("events.runs", "events", ("over",), params={"run": 3, "start": 400}),
    ), background=400, outputs={"events": "events", "threshold": "gev.thresholds.series"})


def test_spec_hash_is_stable_and_round_trips_through_json():
    spec = small_spec()
    again = ProcedureSpec.from_json(spec.to_json())
    assert spec.hash() == again.hash() == small_spec().hash()
    assert small_spec(0.999).hash() != spec.hash()
    assert Step("data.range", "bg", params={"stop": 400}, why="a note").as_dict()["why"] == "a note"


def test_agent_finds_the_synthetic_event_and_traces_every_call():
    ep = make_propagation_episode(n_channels=6, source=2, seed=1)
    agent = ProcedureAgent(small_spec())
    res = agent.run({"x": ep.values})
    start = res.outputs["events"][0][0]
    assert abs(start - ep.event_time) <= 5
    assert [c.name for c in res.trace] == [s.tool for s in small_spec().steps]
    ev = res.evidence()
    assert ev["spec_hash"] == res.spec_hash and ev["provenance"]["library_version"] == "0.3.0"
    json.dumps(ev, default=str)


def test_agent_refuses_a_spec_changed_after_freezing():
    agent = ProcedureAgent(small_spec())
    agent.spec.steps[3].params["gamma"] = 0.5                        # tamper with the frozen plan
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        agent.run({"x": np.zeros((500, 3))})
    with pytest.raises(RuntimeError, match="pre-registered"):
        ProcedureAgent(small_spec()).run({"x": np.zeros((500, 3))}, expected_hash="0" * 64)


def test_spec_validation_rejects_unknown_tools_and_parameters():
    with pytest.raises(ValueError, match="unknown tool"):
        ProcedureAgent(ProcedureSpec("bad", (Step("indicator.magic", "y", ("x",)),), 10))
    with pytest.raises(ValueError, match="above"):
        ProcedureAgent(ProcedureSpec("bad", (Step("threshold.pot", "t", ("x",), params={"gamma": 2.0}),), 10))


def test_no_event_gives_a_stop_reason():
    x = np.random.default_rng(0).normal(size=(800, 4))
    res = ProcedureAgent(small_spec(0.99999)).run({"x": x})
    assert res.outputs["events"] == [] and res.stop_reason == "no_evt_detected"


def test_legacy_preset_reproduces_the_v02_pipeline():
    ep = make_propagation_episode(n_channels=6, source=2, seed=3)
    evt = EVTConfig(baseline_size=400, top_k=3, persistence=3)
    graph = GraphConfig(method="partial", edge_rule="topk", top_k_edges=2)
    direct = GraphEVTPipeline(evt, graph).run_detailed(ep.values)
    via = ProcedureAgent(ProcedureSpec.legacy_v02(evt, graph)).run({"values": ep.values}).outputs["run"]
    assert via.detection.time_index == direct.detection.time_index
    assert np.array_equal(via.detection.indicator, direct.detection.indicator)
    assert np.array_equal(via.ranking.probabilities, direct.ranking.probabilities)


def test_presets_are_valid_plans():
    R = default_registry()
    for spec in (engine_cmapss(), market_sp500(1000, {"e1": (700, 702)}), brain_scalp_eeg(512, [[0, 1], [2, 3]]),
                 brain_scalp_eeg(256, [[0], [1]], rescue=False, reference_storage=False)):
        spec.validate(R)
        assert len(ProcedureAgent(spec, R).plan()) == len(spec.steps)
        assert len(spec.hash()) == 64


class FakeClient:
    def __init__(self, reply):
        self.reply, self.seen = reply, []

    def complete(self, system, user):
        self.seen.append(user)
        return self.reply


def test_spec_advisor_sees_only_the_background_and_its_plan_is_validated():
    good = "Here is the plan:\n" + small_spec().to_json()
    client = FakeClient(good)
    background = np.random.default_rng(1).normal(size=(400, 6))
    spec = SpecAdvisor(client).propose(background)
    assert spec.hash() == small_spec().hash()
    payload = json.loads(client.seen[0])
    assert payload["background_summary"]["background_points"] == 400 and "tools" in payload
    bad = json.loads(small_spec().to_json())
    bad["steps"][3]["params"]["gamma"] = 7
    with pytest.raises(ValueError):
        SpecAdvisor(FakeClient(json.dumps(bad))).propose(background)
    bad["steps"][3]["tool"] = "threshold.invented"
    with pytest.raises(ValueError, match="unknown tool"):
        SpecAdvisor(FakeClient(json.dumps(bad))).propose(background)


def test_invented_numbers_in_a_review_are_flagged():
    ep = make_propagation_episode(n_channels=6, source=2, seed=1)
    res = ProcedureAgent(small_spec()).run({"x": ep.values})
    evidence = res.evidence()
    start = res.outputs["events"][0][0]
    assert verify_numbers(f"The event starts at point {start}.", evidence) == []
    assert verify_numbers("The event starts at point 123456.", evidence)
