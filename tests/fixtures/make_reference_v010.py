"""Write the v0.1.0 reference outputs used by the backward-compatibility test.

Run once on the v0.1.0 code (commit fa7891e) with ``python tests/fixtures/make_reference_v010.py``.
The stored arrays are compared bitwise with ``onset=None`` runs of later versions.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_evt_agent import EVTConfig, GraphConfig, GraphEVTPipeline  # noqa: E402
from graph_evt_agent.synthetic import make_propagation_episode, make_univariate_episode  # noqa: E402


def reference_cases():
    """(name, pipeline, values) triples; shared with the test so both sides run the same cases."""
    rng = np.random.default_rng(7)
    data = rng.normal(0, 1, (240, 4))
    data[180:190, 2] += np.linspace(12, 5, 10)
    data[183:193, 1] += np.linspace(8, 3, 10)
    cases = [
        ("nd_sample", GraphEVTPipeline(EVTConfig(150, top_k=2, persistence=2)), data),
        ("1d_sample", GraphEVTPipeline(EVTConfig(150, persistence=2)), data[:, 2]),
        ("nd_quiet", GraphEVTPipeline(EVTConfig(150, top_k=2, persistence=2)), data[:170]),
    ]
    for seed in range(3):
        episode = make_univariate_episode(baseline_size=400, seed=seed)
        cases.append((f"1d_episode_{seed}", GraphEVTPipeline(EVTConfig(400)), episode.values))
        cases.append((f"1d_episode_r1_{seed}", GraphEVTPipeline(EVTConfig(400, persistence=1)),
                      episode.values[:, 0]))
    for seed, method in enumerate(("auto", "ar", "dfa", "corr")):
        episode = make_propagation_episode(n_channels=5, source=seed % 5, seed=seed)
        cases.append((f"nd_episode_{method}",
                      GraphEVTPipeline(EVTConfig(400), GraphConfig(method=method)), episode.values))
    return cases


def flatten(result) -> dict[str, np.ndarray]:
    """Every numeric/string output of ``run_detailed`` as plain arrays."""
    d = result.detection
    out = {
        "detected": np.array(d.detected), "time_index": np.array(-1 if d.time_index is None
                                                                  else d.time_index),
        "alarm_threshold": np.array(d.alarm_threshold), "indicator": d.indicator,
        "location": d.location, "scale": d.scale,
        "plan": np.array([result.plan.route, str(result.plan.baseline_stationary),
                          "|".join(result.plan.initial_actions),
                          "|".join(result.plan.completed_actions), str(result.plan.stop_reason)]),
        "profile": np.array([result.input_profile.kind, str(result.input_profile.n_time),
                             str(result.input_profile.n_channels)]),
    }
    if result.graph is not None:
        out.update(adjacency=result.graph.adjacency, dependence=result.graph.dependence,
                   graph_method=np.array(result.graph.method))
    if result.ranking is not None:
        out.update(node_ids=result.ranking.node_ids, probabilities=result.ranking.probabilities,
                   features=result.ranking.features)
    return out


if __name__ == "__main__":
    arrays = {}
    for name, pipeline, values in reference_cases():
        for key, value in flatten(pipeline.run_detailed(values)).items():
            arrays[f"{name}/{key}"] = value
    np.savez(Path(__file__).with_name("reference_v010.npz"), **arrays)
    print(f"wrote {len(arrays)} arrays")
