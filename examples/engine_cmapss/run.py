"""Engine example: C-MAPSS FD001, 100 engines run to failure. Usage: python examples/engine_cmapss/run.py

Writes results/result.json, results/check.json and four figures, and compares the numbers with expected.json.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import finish

from graph_evt_agent import visualization as viz
from graph_evt_agent import worked_examples as WE

HERE = Path(__file__).resolve().parent


def figures(r: dict, out: Path) -> None:
    ex = r["example"]
    run = r["_runs"][ex["engine"]]
    o = run.outputs
    fig = viz.plot_ratio_events({"Mahalanobis (GEV)": o["indicator"]}, {"Mahalanobis (GEV)": o["threshold_gev"]},
                                [(a, a + 1) for a in o["alarms_gev"][:1]], background=60, unit="cycle")
    fig.axes[0].set_title(f"engine {ex['engine']}: first alarm {ex['life'] - o['alarms_gev'][0]} cycles before failure", fontsize=9)
    fig.savefig(out / "when.png", dpi=150, bbox_inches="tight")
    c = r["gamma_curve"]
    fig = viz.plot_calibration([x["gamma"] for x in c], [x["false_alarm_engines"] for x in c], [x["nominal"] for x in c],
                               working=0.99, ylabel="share of engines with a false alarm (cycles 31–60)")
    fig.savefig(out / "calibration.png", dpi=150, bbox_inches="tight")
    fig = viz.plot_where_units(ex["units"], ex["latency"], ex["footprint"], ex["residual_z"], ex["groups"],
                               latency_label="cycles before failure")
    fig.savefig(out / "where_units.png", dpi=150, bbox_inches="tight")
    fig = viz.plot_graph_where(ex["units"], o["adjacency"], np.array(ex["latency"], float), ex["footprint"],
                               order=o["cascade"]["order"])
    fig.savefig(out / "where_graph.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    result = WE.engine()
    code = finish(result, HERE)
    figures(result, HERE / "results")
    sys.exit(code)
