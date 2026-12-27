"""The three worked examples end to end: data → preset → agent → numbers, as plain dictionaries.

``engine()``, ``market()`` and ``brain()`` download (once) and check their data, run the preset with
:class:`~graph_evt_agent.procedure.ProcedureAgent` and return the numbers that ``examples/*/expected.json`` freezes.
The example scripts, the notebooks and the data tests call these functions, so there is one definition of each run.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import datasets as D
from .evaluation import score_events
from .presets import (
    CMAPSS_MODULES,
    CMAPSS_NAMES,
    CMAPSS_SENSORS,
    GAMMAS,
    brain_scalp_eeg,
    engine_cmapss,
    market_sp500,
)
from .procedure import ProcedureAgent
from .tools import default_registry
from .tools.processing import run_probability
from .tools.where import hemisphere, scalp_adjacency, sign_test


def engine(fd: str = "FD001", gammas: tuple[float, ...] = GAMMAS, curve: bool = True) -> dict[str, Any]:
    """C-MAPSS: detection, healthy-cycle false alarms, the γ curve and "where" for every engine."""
    engines = D.load_cmapss(fd, CMAPSS_SENSORS)
    registry = default_registry()
    agent = ProcedureAgent(engine_cmapss(), registry)
    runs = {u: agent.run({"X": X}, checksums=D.checksums([f"train_{fd}.txt"])) for u, X in engines.items()}
    out = {u: r.outputs for u, r in runs.items()}
    life = {u: len(X) for u, X in engines.items()}
    lead = {k: [life[u] - o[f"alarms_{k}"][0] for u, o in out.items() if o[f"alarms_{k}"]] for k in ("gev", "pot")}
    rho = np.array([o["rho"] for o in out.values()])
    med = float(np.median(list(life.values())))
    example = min(life, key=lambda u: (abs(life[u] - med), u))
    ex = out[example]
    res: dict[str, Any] = {
        "engines": len(engines), "spec_hash": agent.frozen_hash,
        "detected_gev": sum(bool(o["alarms_gev"]) for o in out.values()),
        "detected_pot": sum(bool(o["alarms_pot"]) for o in out.values()),
        "median_lead_gev": float(np.median(lead["gev"])), "median_lead_pot": float(np.median(lead["pot"])),
        "false_alarm_engines_gev": sum(bool(o["fa_gev"]) for o in out.values()),
        "false_alarm_engines_pot": sum(bool(o["fa_pot"]) for o in out.values()),
        "where_agreement": sign_test(rho),
        "example": {"engine": int(example), "life": life[example],
                    "units": [CMAPSS_NAMES[s] for s in CMAPSS_SENSORS], "groups": [CMAPSS_MODULES[s] for s in CMAPSS_SENSORS],
                    "latency": ex["latency"].tolist(), "footprint": ex["footprint"].tolist(),
                    "residual_z": ex["residual_z"].tolist(), "rho": ex["rho"],
                    "cascade_order": [CMAPSS_NAMES[CMAPSS_SENSORS[i]] for i in ex["cascade"]["order"]],
                    "earliest_module": ex["cascade"].get("earliest_group")},
        "_runs": runs,
    }
    if curve:
        rows = []
        for g in gammas:
            a = ProcedureAgent(engine_cmapss(gamma_gev=g, where=False), registry)
            o = [a.run({"X": X}).outputs for X in engines.values()]
            rows.append({"gamma": g, "detected": float(np.mean([bool(x["alarms_gev"]) for x in o])),
                         "false_alarm_engines": float(np.mean([bool(x["fa_gev"]) for x in o])),
                         "nominal": run_probability(1 - g, 10, 2)})
        res["gamma_curve"] = rows
    return res


EPISODES = {"2015-08": ("2015-08-20", "2015-08-24"), "2016-06": ("2016-06-23", "2016-06-24"),
            "2016-09": ("2016-09-08", "2016-09-09"), "2018-02": ("2018-02-01", "2018-02-05")}


def market(episodes: dict[str, tuple[str, str]] = EPISODES, gammas: tuple[float, ...] = GAMMAS) -> dict[str, Any]:
    """S&P 500: extreme days, weekly extremes, declustering, the γ curve and "where" by sector per episode."""
    M = D.load_sp500()
    dates = M["dates"]
    idx = {k: (dates.index(a), dates.index(b)) for k, (a, b) in episodes.items()}
    agent = ProcedureAgent(market_sp500(len(dates), idx, gammas=gammas))
    run = agent.run({"R": M["R"], "sectors": M["sectors"]},
                    checksums=D.checksums(["all_stocks_5yr.csv", "constituents_financials_2018-02-08.csv"]))
    o = run.outputs
    L = run.workspace["L"]
    rhos = {k: o[f"rho {k}"] for k in episodes}
    return {
        "stocks": len(M["tickers"]), "days": len(dates), "test_days": len(dates) - 500, "spec_hash": agent.frozen_hash,
        "corporate_action_fixes": len(M["fixes"]), "threshold": o["threshold"],
        "extreme_days": {dates[i]: float(L[i]) for i in o["extreme_days"]},
        "expected_days": (1 - 0.998) * (len(dates) - 500),
        "extreme_weeks": [dates[i] for i in o["extreme_weeks"]], "clusters": o["clusters"],
        "gamma_curve": o["curve"], "where_rho": rhos, "where_agreement": sign_test(np.array(list(rhos.values()))),
        "example": {"episode": "2015-08", "footprint": o["footprint 2015-08"], "residual_z": o["residual_z 2015-08"]},
        "_run": run, "_dates": dates,
    }


def brain(record: str = "PN13-3", channels: list[str] | None = None, reference_storage: bool = True,
          gammas: tuple[float, ...] = (0.9, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999)) -> dict[str, Any]:
    """Scalp EEG, one Siena record: the two-path detector, its scoring, a γ curve and a per-channel "where"."""
    channels = channels or D.SIENA_PN13_CHANNELS
    patient = record.split("-")[0]
    seizure = next(s for s in D.siena_seizures(patient) if s["file"] == f"{record}.edf")
    rec = D.siena_record(record)
    x = rec.signal(channels)
    fs = int(rec.fs)
    groups = [[i for i, n in enumerate(channels) if hemisphere(n) == h] for h in "LR"]
    registry = default_registry()
    agent = ProcedureAgent(brain_scalp_eeg(fs, groups, reference_storage=reference_storage), registry)
    run = agent.run({"x": x}, checksums=D.checksums([f"siena/{patient}/{record}.edf",
                                                     f"siena/{patient}/Seizures-list-{patient}.txt"]))
    ws, o = run.workspace, run.outputs
    on, end, bg = int(seizure["onset"]), int(seizure["end"]), 3600
    score = score_events(o["events"], on, end, bg)
    hours = score["span"] / 3600
    # γ curve on this record: the main path's thresholds re-fitted at each level, false events per hour
    curve = []
    for g in gammas:
        thr = registry.call("threshold.gev_block", ws["main"], mask=ws["art"], background=bg, gamma=g, sidak=True, skip=300)
        over = registry.call("events.any_above", ws["main"], thr["thresholds"], skip=300)
        ev = registry.call("events.runs", over, run=10, gap=10)
        s = score_events(ev, on, end, bg)
        curve.append({"gamma": g, "false_per_hour": s["false_events"] / hours, "hit": s["hit"], "latency": s["latency"],
                      "nominal_per_hour_bound": 8 * (360 + 120) * (1 - g ** (1 / 16))})
    # "where" per channel (descriptive, this record): the channel's strongest main-path family, 10-point mean
    U = np.max([ws["zs"][(f, 10)] for f in ws["families"]], 0)
    lat = registry.call("where.latency", U, background=bg, block=10, gamma=0.99, run=1, reference=on, start=on - 60)
    thr_u = registry.call("where.thresholds", U, ws["clean"], u_q=0.9, gamma=0.99)
    foot = registry.call("where.footprint", U, thr_u, slice(on, end))
    rz = registry.call("where.residual_z", U, slice(on, end), slice(on - 300, on - 60))
    A = scalp_adjacency(channels)
    cas = registry.call("where.cascade", lat, A, [hemisphere(n) for n in channels])
    return {
        "record": record, "channels": channels, "points": len(ws["main"][next(iter(ws["main"]))]),
        "spec_hash": agent.frozen_hash, "onset": on, "end": end, "background": bg,
        "events": [list(map(int, e)) for e in o["events"]], "rescued": [list(map(int, e)) for e in o["rescued"]],
        "artifact_points": int(ws["art"].sum()), **score,
        "false_per_hour": score["false_events"] / hours, "gamma_curve": curve,
        "where": {"latency": lat.tolist(), "footprint": foot.tolist(), "residual_z": rz.tolist(),
                  "rho": registry.call("where.agreement", foot, rz), "cascade_order": [channels[i] for i in cas["order"]],
                  "earliest_hemisphere": cas.get("earliest_group"), "adjacency": A},
        "_run": run,
    }


def public(result: dict[str, Any]) -> dict[str, Any]:
    """The JSON-ready part of a result (keys starting with ``_`` and arrays dropped)."""
    def clean(v: Any) -> Any:
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items() if not str(k).startswith("_") and not isinstance(x, np.ndarray)}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v
    return clean(result)


def _get(result: dict[str, Any], path: str) -> Any:
    value: Any = result
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def compare(result: dict[str, Any], expected: dict[str, Any]) -> list[dict[str, Any]]:
    """Check a result against ``expected.json``: one row per check with the expected and the reproduced value.

    Each check is ``{"key": "dotted.path", "expected": value, "tol": absolute tolerance (numbers, lists)}``.
    """
    pub = public(result)
    rows = []
    for c in expected["checks"]:
        try:
            got = _get(pub, c["key"])
        except (KeyError, IndexError, TypeError):
            got = None
        exp, tol = c["expected"], c.get("tol", 0)
        if isinstance(exp, list) and isinstance(got, list) and len(exp) == len(got):
            ok = all((abs(a - b) <= tol) if isinstance(a, (int, float)) and not isinstance(a, bool) else a == b
                     for a, b in zip(exp, got))
        elif isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(got, (int, float)):
            ok = abs(exp - got) <= tol
        else:
            ok = exp == got
        rows.append({"key": c["key"], "expected": exp, "reproduced": got, "ok": bool(ok), "source": c.get("source", "")})
    return rows
