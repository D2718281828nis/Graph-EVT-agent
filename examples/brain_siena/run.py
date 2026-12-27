"""Brain example: Siena scalp EEG, record PN13-3 (seizure 3 of patient PN13). Usage: python examples/brain_siena/run.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import finish

from graph_evt_agent import visualization as viz
from graph_evt_agent import worked_examples as WE
from graph_evt_agent.tools.where import POS_1020, hemisphere

HERE = Path(__file__).resolve().parent


def figures(r: dict, out: Path) -> None:
    run = r["_run"]
    o = run.outputs
    for name, window in (("when_record.png", None), ("when_seizure.png", (r["onset"] - 600, r["end"] + 300))):
        fig = viz.plot_ratio_events(o["main"], o["thresholds_main"], o["events"], background=r["background"],
                                    onset=r["onset"], end=r["end"], rescued=o["rescued"], window=window, unit="second")
        fig.axes[0].set_title(f"{r['record']}: main path, {len(o['events'])} events; seizure hit at "
                              f"{r['latency']:+d} s; {r['false_events']} false events", fontsize=9)
        fig.savefig(out / name, dpi=150, bbox_inches="tight")
    c = r["gamma_curve"]
    fig = viz.plot_calibration([x["gamma"] for x in c], [x["false_per_hour"] for x in c],
                               [x["nominal_per_hour_bound"] for x in c], working=0.99,
                               ylabel="false events per hour (this record)")
    fig.savefig(out / "calibration.png", dpi=150, bbox_inches="tight")
    w = r["where"]
    fig = viz.plot_where_units(r["channels"], w["latency"], w["footprint"], w["residual_z"],
                               [hemisphere(n) for n in r["channels"]], latency_label="seconds after onset")
    fig.savefig(out / "where_units.png", dpi=150, bbox_inches="tight")
    order = [r["channels"].index(n) for n in w["cascade_order"]]
    fig = viz.plot_graph_where(r["channels"], w["adjacency"], np.array(w["latency"], float), w["footprint"],
                               positions=POS_1020, order=order)
    fig.savefig(out / "where_graph.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    result = WE.brain()
    code = finish(result, HERE)
    figures(result, HERE / "results")
    sys.exit(code)
