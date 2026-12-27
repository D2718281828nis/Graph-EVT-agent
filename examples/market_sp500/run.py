"""Market example: S&P 500, 470 stocks, 2013–2018. Usage: python examples/market_sp500/run.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import finish

from graph_evt_agent import visualization as viz
from graph_evt_agent import worked_examples as WE
from graph_evt_agent.tools.where import group_adjacency

HERE = Path(__file__).resolve().parent


def figures(r: dict, out: Path) -> None:
    ws = r["_run"].workspace
    fig = viz.plot_ratio_events({"L": ws["L"]}, {"L": r["threshold"]}, [(i, i + 1) for i in ws["extreme_days"]],
                                background=500, unit="trading day")
    fig.axes[0].set_title(f"market loss: {len(ws['extreme_days'])} extreme days against {r['expected_days']:.1f} expected",
                          fontsize=9)
    fig.savefig(out / "when.png", dpi=150, bbox_inches="tight")
    c = r["gamma_curve"]
    fig = viz.plot_calibration([x["gamma"] for x in c], [x["observed"] for x in c], [x["expected"] for x in c],
                               working=0.998, ylabel="extreme days in the test period")
    fig.savefig(out / "calibration.png", dpi=150, bbox_inches="tight")
    ex = r["example"]
    names = list(ex["footprint"])
    fig = viz.plot_where_units(names, [0.0] * len(names), [ex["footprint"][k] for k in names],
                               [ex["residual_z"][k] for k in names], latency_label="(one-day event: no latency)")
    fig.axes[0].set_visible(False)
    fig.savefig(out / "where_units.png", dpi=150, bbox_inches="tight")
    A = group_adjacency(names)
    fig = viz.plot_graph_where(names, A, [ex["residual_z"][k] for k in names], [ex["footprint"][k] for k in names])
    fig.axes[0].set_title("sectors, 2015-08: colour = residual z, size = footprint", fontsize=8)
    fig.savefig(out / "where_graph.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    result = WE.market()
    code = finish(result, HERE)
    figures(result, HERE / "results")
    sys.exit(code)
