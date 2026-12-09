"""Benchmark DFA detection and onset refinement on the 1-D route.

Usage: python scripts/benchmark_dfa_onset.py [--seeds 100] [--train-seeds 20] [--jobs 8]

Grid: burst magnitude M (in σ) × ΔH × persistence r × background, ``--seeds`` reported seeds
per cell, plus event-free runs per background and r. ``scales``, ``window``, ``statistic`` and
``lookback`` (and the CUSUM competitor's drift and lookback) are tuned on separate training
seeds (10_000 + …); reported seeds are 0 … seeds − 1 and event-free seeds 20_000 + ….

Methods (onset estimate in brackets):

(a) amplitude EVT [run start τ_r − r + 1];
(b) (a) + DFA refinement [refine_onset];
(c) (a) + CUSUM refinement on AR-innovation energy [energy_cusum_onset];
(d) DFA indicator alone [DFA run start];
(e) rule "either" + DFA refinement [refine_onset];
(f) rolling innovation-variance indicator alone [run start] – a plain variance competitor
    to (d), calibrated exactly like the DFA indicator.

Writes docs/benchmarks/dfa_onset.md and docs/benchmarks/dfa_onset_cells.csv.
"""
import argparse
import csv
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph_evt_agent import EVTConfig
from graph_evt_agent.evt import persistent_runs, pot_threshold
from graph_evt_agent.onset import (
    DFAOnsetConfig,
    _robust_z,
    detect_dfa,
    energy_cusum_onset,
    refine_onset,
)
from graph_evt_agent.synthetic import make_hurst_burst_episode
from graph_evt_agent.temporal import _ar_innovations

BASELINE = 400
MAGNITUDES = (0.5, 1.0, 2.0, 4.0)
DELTA_H = (0.0, 0.2, 0.4)
PERSISTENCE = (1, 2, 3)
BACKGROUNDS = ("white", "ar1", "periodic")
METHODS = ("a", "b", "c", "d", "e", "f")
METHOD_NAMES = {
    "a": "(a) amplitude EVT, τ_r − r + 1",
    "b": "(b) (a) + DFA refinement",
    "c": "(c) (a) + energy-CUSUM refinement",
    "d": "(d) DFA indicator alone",
    "e": "(e) rule \"either\" + DFA refinement",
    "f": "(f) variance indicator alone",
}
# (scales, window) pairs that satisfy window >= 4 * max(scales), times two statistics.
TUNE_DETECTION = [{"scales": s, "window": w, "statistic": k}
                  for (s, w), k in itertools.product(
                      (((4, 8, 16), 64), ((4, 8, 16), 128), ((8, 16, 32), 128),
                       ((4, 8, 16, 32), 128)),
                      ("fluctuation", "both"))]
TUNE_LOOKBACK = (64, 128, 256)
TUNE_DRIFT = (0.25, 0.5, 1.0, 2.0)
TOLERANCES = (8, 16)
TRAIN_OFFSET, FREE_OFFSET = 10_000, 20_000


def variance_alarm(values, config: DFAOnsetConfig, persistence: int):
    """(f): log mean e² in the trailing window, robust z, bootstrap POT – as the DFA path."""
    innovations, _ = _ar_innovations(values, BASELINE, config.ar_order)
    window, offset = config.window, config.ar_order
    first = offset + window - 1
    cumulative = np.concatenate([[0.0], np.cumsum(innovations ** 2)])
    stat = np.full(len(values), np.nan)
    ends = np.arange(first, len(values))
    stat[first:] = np.log((cumulative[ends + 1] - cumulative[ends + 1 - window]) / window + 1e-12)
    baseline = stat[first:BASELINE, None]
    pool = innovations[offset:BASELINE]
    rng = np.random.default_rng(config.random_state)
    draws = pool[rng.integers(0, len(pool), (config.n_bootstrap, window))]
    reference = _robust_z(np.log(np.mean(draws ** 2, axis=1) + 1e-12)[:, None], baseline)
    threshold = pot_threshold(reference, config.tail_quantile, config.alarm_probability)
    runs = persistent_runs(_robust_z(stat[:, None], baseline) > threshold, BASELINE, persistence)
    return int(runs[0]) if len(runs) else None


def series(magnitude, delta_h, background, seed):
    episode = make_hurst_burst_episode(baseline_size=BASELINE, magnitude=magnitude,
                                       delta_hurst=delta_h, background=background, seed=seed)
    return episode.values[:, 0], episode.event_time


def evaluate_series(job):
    """All methods on one series. Returns {method: (alarm, onset)} plus tuning extras."""
    magnitude, delta_h, background, r, seed, detection_kw, lookbacks, drifts, tuning = job
    values, truth = series(magnitude, delta_h, background, seed)
    evt = EVTConfig(BASELINE, top_k=1, persistence=r)
    base = DFAOnsetConfig(persistence=r, **detection_kw)
    out = {"truth": truth}
    amplitude = detect_dfa(values, evt, replace(base, rule="amplitude"))
    dfa = detect_dfa(values, evt, replace(base, rule="dfa"))
    either = detect_dfa(values, evt, replace(base, rule="either"))
    for lookback in lookbacks:
        config = replace(base, lookback=lookback)
        out[("b", lookback)] = (amplitude.alarm_time,
                                refine_onset(values, amplitude, evt, config).onset_time)
        out[("e", lookback)] = (either.alarm_time,
                                refine_onset(values, either, evt, config).onset_time)
        for drift in drifts:
            onset = (energy_cusum_onset(values, BASELINE, amplitude.alarm_time,
                                        amplitude.decision_time, lookback=lookback, drift=drift)
                     if amplitude.detected else None)
            out[("c", lookback, drift)] = (amplitude.alarm_time, onset)
    out["a"] = (amplitude.alarm_time, amplitude.alarm_time)
    out["d"] = (dfa.alarm_time, dfa.alarm_time)
    if not tuning:
        alarm = variance_alarm(values, base, r)
        out["f"] = (alarm, alarm)
    return (magnitude, delta_h, background, r, seed), out


def cell_metrics(rows, key):
    """Detection/early rates over event series; |error| over hits; within ±δ over all events."""
    hits, early, errors = 0, 0, []
    for row in rows:
        alarm, onset = row[key]
        truth = row["truth"]
        if alarm is None:
            continue
        if alarm < truth:
            early += 1
            continue
        hits += 1
        errors.append(abs(onset - truth))
    n = len(rows)
    errors = np.asarray(errors, dtype=float)
    metrics = {"n": n, "detection": hits / n, "early": early / n,
               "mean_abs": float(errors.mean()) if len(errors) else np.nan,
               "median_abs": float(np.median(errors)) if len(errors) else np.nan}
    for tolerance in TOLERANCES:
        metrics[f"within_{tolerance}"] = float(np.sum(errors <= tolerance)) / n
    return metrics


def run_jobs(jobs, workers):
    if workers == 1:
        return [evaluate_series(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(evaluate_series, jobs, chunksize=8))


def tune(train_seeds, workers):
    """Pick detection settings, DFA lookback and CUSUM (lookback, drift) on training seeds."""
    cells = list(itertools.product(MAGNITUDES, DELTA_H, BACKGROUNDS, PERSISTENCE))
    scores = {}
    for index, detection_kw in enumerate(TUNE_DETECTION):
        jobs = [(m, dh, bg, r, TRAIN_OFFSET + seed, detection_kw, TUNE_LOOKBACK, TUNE_DRIFT, True)
                for m, dh, bg, r in cells for seed in range(train_seeds)]
        results = run_jobs(jobs, workers)
        for lookback in TUNE_LOOKBACK:
            within = cell_metrics([out for _, out in results], ("e", lookback))["within_16"]
            scores[("e", index, lookback)] = within
            for drift in TUNE_DRIFT:
                scores[("c", index, lookback, drift)] = cell_metrics(
                    [out for _, out in results], ("c", lookback, drift))["within_16"]
        print(f"  tuned {index + 1}/{len(TUNE_DETECTION)} {detection_kw}", flush=True)
    best_e = max((k for k in scores if k[0] == "e"), key=lambda k: scores[k])
    # The CUSUM competitor uses the amplitude alarm only, so its detection settings do not
    # matter; take its best (lookback, drift) under the chosen detection settings.
    best_c = max((k for k in scores if k[0] == "c" and k[1] == best_e[1]), key=lambda k: scores[k])
    return {"detection": TUNE_DETECTION[best_e[1]], "lookback": best_e[2],
            "cusum_lookback": best_c[2], "cusum_drift": best_c[3],
            "train_within_16_e": scores[best_e], "train_within_16_c": scores[best_c],
            "table": {k: v for k, v in scores.items() if k[0] == "e"}}


def evaluate(choice, seeds, free_seeds, workers):
    detection_kw, lookback = choice["detection"], choice["lookback"]
    cl, cd = choice["cusum_lookback"], choice["cusum_drift"]
    lookbacks = tuple(sorted({lookback, cl}))
    jobs = [(m, dh, bg, r, seed, detection_kw, lookbacks, (cd,), False)
            for m, dh, bg, r in itertools.product(MAGNITUDES, DELTA_H, BACKGROUNDS, PERSISTENCE)
            for seed in range(seeds)]
    jobs += [(0.0, 0.0, bg, r, FREE_OFFSET + seed, detection_kw, lookbacks, (cd,), False)
             for bg in BACKGROUNDS for r in PERSISTENCE for seed in range(free_seeds)]
    results = run_jobs(jobs, workers)
    keys = {"a": "a", "b": ("b", lookback), "c": ("c", cl, cd), "d": "d", "e": ("e", lookback),
            "f": "f"}
    return results, keys


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(value, digits=2):
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else (
        f"{value:.{digits}f}")


def summarise(results, keys):
    events = {}
    free = {}
    for (m, dh, bg, r, seed), out in results:
        target = free if m == 0 else events
        target.setdefault((m, dh, bg, r), []).append(out)
    return events, free


def grouped(events, keys, by):
    """Pool rows over the grid dimensions not in ``by`` (0=M, 1=ΔH, 2=background, 3=r)."""
    groups = {}
    for cell, rows in events.items():
        groups.setdefault(tuple(cell[i] for i in by), []).extend(rows)
    return {group: {method: cell_metrics(rows, keys[method]) for method in METHODS}
            for group, rows in sorted(groups.items())}


def false_alarms(free, keys):
    rates = {}
    for (m, dh, bg, r), rows in sorted(free.items(), key=lambda item: (item[0][3], item[0][2])):
        rates[(bg, r)] = {method: float(np.mean([row[keys[method]][0] is not None
                                                 for row in rows])) for method in METHODS}
        rates[(bg, r)]["n"] = len(rows)
    return rates


def pulse_rows(seeds, choice, workers):
    """Extra failure case: the original 8σ, 25-sample AR(1) pulse (make_univariate_episode)."""
    from graph_evt_agent.synthetic import make_univariate_episode
    out = []
    detection_kw, lookback = choice["detection"], choice["lookback"]
    for seed in range(seeds):
        episode = make_univariate_episode(baseline_size=BASELINE, seed=seed)
        values, truth = episode.values[:, 0], episode.event_time
        evt = EVTConfig(BASELINE, top_k=1, persistence=3)
        base = DFAOnsetConfig(persistence=3, lookback=lookback, **detection_kw)
        amplitude = detect_dfa(values, evt, replace(base, rule="amplitude"))
        either = detect_dfa(values, evt, replace(base, rule="either"))
        dfa = detect_dfa(values, evt, replace(base, rule="dfa"))
        cusum = energy_cusum_onset(values, BASELINE, amplitude.alarm_time, amplitude.decision_time,
                                   lookback=choice["cusum_lookback"], drift=choice["cusum_drift"])
        alarm = variance_alarm(values, base, 3)
        out.append({"truth": truth, "a": (amplitude.alarm_time, amplitude.alarm_time),
                    "b": (amplitude.alarm_time, refine_onset(values, amplitude, evt, base).onset_time),
                    "c": (amplitude.alarm_time, cusum), "d": (dfa.alarm_time, dfa.alarm_time),
                    "e": (either.alarm_time, refine_onset(values, either, evt, base).onset_time),
                    "f": (alarm, alarm)})
    return {method: cell_metrics(out, method) for method in METHODS}


def metric_row(label, metrics):
    return [label, fmt(metrics["detection"]), fmt(metrics["early"]), fmt(metrics["mean_abs"], 1),
            fmt(metrics["median_abs"], 1), fmt(metrics["within_8"]), fmt(metrics["within_16"])]


METRIC_HEADER = ["method", "detection", "early", "mean abs err", "median abs err",
                 "within ±8", "within ±16"]


def write_report(path, choice, events, free, keys, pulse, args, elapsed):
    overall = {method: cell_metrics([row for rows in events.values() for row in rows],
                                    keys[method]) for method in METHODS}
    fa = false_alarms(free, keys)
    by_mh = grouped(events, keys, (0, 1))
    by_r = grouped(events, keys, (3,))
    by_bg = grouped(events, keys, (2,))
    detection_kw = choice["detection"]
    parts = [f"""# Benchmark: DFA detection and onset refinement (1-D)

Generated by `python scripts/benchmark_dfa_onset.py --seeds {args.seeds} --train-seeds \
{args.train_seeds} --free-seeds {args.free_seeds}` in {elapsed / 60:.1f} min. Every number below
is measured on the reported seeds; nothing was tuned on them.

## Setup

* Series: `make_hurst_burst_episode` – baseline {BASELINE}, length 640, onset t* = 440, burst
  `M·σ·g(t − t*)·η^H(t − t*)` of 160 samples (rise 4, cosine taper over the last 40),
  `H = 0.5 + ΔH`; background white noise, AR(1) (φ = 0.5) or
  `Σ A_k sin(2πt/T_k + φ_k) + ε_t` (A = 1, 0.6, 0.4; T = 50, 23, 11).
* Grid: M ∈ {{{", ".join(map(str, MAGNITUDES))}}} σ, ΔH ∈ {{{", ".join(map(str, DELTA_H))}}},
  r ∈ {{{", ".join(map(str, PERSISTENCE))}}} (amplitude and DFA), 3 backgrounds; {args.seeds}
  seeds per cell ({len(events)} cells, {sum(len(v) for v in events.values())} event series) and
  {args.free_seeds} event-free series per (background, r).
* Amplitude EVT: `EVTConfig(400, top_k=1, tail_quantile=0.95, alarm_probability=0.999, \
persistence=r)`.
* DFA: `DFAOnsetConfig` defaults except the tuned fields; `calibration="bootstrap"`.
* Detection rate = alarm at or after t*; early = alarm before t* (both over event series).
  |error| = |t̂ − t*| over detected (non-early) series; "within ±δ" counts all event series, so
  misses and early alarms count as failures.

## Tuning (training seeds {TRAIN_OFFSET}…{TRAIN_OFFSET + args.train_seeds - 1}, {args.train_seeds} \
per cell)

Objective: share of event series with |t̂ − t*| ≤ 16 for method (e), over the whole grid.

| scales | window | statistic | lookback | train within ±16 (e) |
|---|---|---|---|---|
""" + "\n".join(f"| {TUNE_DETECTION[k[1]]['scales']} | {TUNE_DETECTION[k[1]]['window']} | "
                f"{TUNE_DETECTION[k[1]]['statistic']} | {k[2]} | {v:.3f} |"
                for k, v in sorted(choice["table"].items(), key=lambda item: -item[1])) + f"""

Chosen: scales = {detection_kw['scales']}, window = {detection_kw['window']}, statistic =
"{detection_kw['statistic']}", lookback = {choice['lookback']}. CUSUM competitor (tuned on the same
training seeds, objective within ±16 for (c)): lookback = {choice['cusum_lookback']}, drift k =
{choice['cusum_drift']} (train within ±16: {choice['train_within_16_c']:.3f}).

## Overall (all {len(events)} cells pooled)

{table(METRIC_HEADER, [metric_row(METHOD_NAMES[m], overall[m]) for m in METHODS])}

## False alarms on event-free series (share with any alarm, 240 post-baseline samples)

{table(["background", "r", "n"] + [METHOD_NAMES[m] for m in METHODS],
       [[bg, str(r), str(v["n"])] + [fmt(v[m], 3) for m in METHODS]
        for (bg, r), v in fa.items()])}

(b) and (c) share the amplitude alarm of (a); (e) uses the Šidák split γ_each = γ^(1/2).
"""]
    parts.append("## By burst magnitude and ΔH (pooled over background and r)\n")
    rows = []
    for (m, dh), metrics in by_mh.items():
        for method in METHODS:
            rows.append([f"{m}", f"{dh}"] + metric_row(METHOD_NAMES[method], metrics[method]))
    parts.append(table(["M", "ΔH"] + METRIC_HEADER, rows))
    parts.append("\n## By persistence r (pooled)\n")
    parts.append(table(["r"] + METRIC_HEADER,
                       [[str(r)] + metric_row(METHOD_NAMES[m], metrics[m])
                        for (r,), metrics in by_r.items() for m in METHODS]))
    parts.append("\n## By background (pooled)\n")
    parts.append(table(["background"] + METRIC_HEADER,
                       [[bg] + metric_row(METHOD_NAMES[m], metrics[m])
                        for (bg,), metrics in by_bg.items() for m in METHODS]))
    parts.append(f"""
## Failure case: short amplitude pulse

`make_univariate_episode` (AR(1), 8σ pulse of 25 samples, r = 3, {args.seeds} seeds). The pulse
is shorter than the window, so the contrast is flat over every τ whose post-window still holds
the whole pulse, and refinement drifts early.

{table(METRIC_HEADER, [metric_row(METHOD_NAMES[m], pulse[m]) for m in METHODS])}
""")
    parts.append("\nPer-cell numbers: [dfa_onset_cells.csv](dfa_onset_cells.csv).\n")
    path.write_text("\n".join(parts))


def write_cells(path, events, keys):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["M", "delta_H", "background", "r", "method", "n", "detection", "early",
                         "mean_abs", "median_abs", "within_8", "within_16"])
        for cell, rows in sorted(events.items()):
            for method in METHODS:
                metrics = cell_metrics(rows, keys[method])
                writer.writerow(list(cell) + [method] + [
                    metrics[k] if isinstance(metrics[k], int) else f"{metrics[k]:.4f}"
                    for k in ("n", "detection", "early", "mean_abs", "median_abs", "within_8",
                              "within_16")])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--train-seeds", type=int, default=20)
    parser.add_argument("--free-seeds", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "benchmarks" / "dfa_onset.md")
    args = parser.parse_args()
    start = time.time()
    print("tuning on training seeds …", flush=True)
    choice = tune(args.train_seeds, args.jobs)
    print(f"chosen {choice['detection']} lookback={choice['lookback']} "
          f"cusum=({choice['cusum_lookback']}, {choice['cusum_drift']})", flush=True)
    print("evaluating reported seeds …", flush=True)
    results, keys = evaluate(choice, args.seeds, args.free_seeds, args.jobs)
    events, free = summarise(results, keys)
    pulse = pulse_rows(args.seeds, choice, args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.out, choice, events, free, keys, pulse, args, time.time() - start)
    write_cells(args.out.with_name("dfa_onset_cells.csv"), events, keys)
    print(f"wrote {args.out} in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
