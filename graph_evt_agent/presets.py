"""Three worked presets of the procedure: engine (C-MAPSS), market (S&P 500) and brain (scalp EEG, Siena).

Each preset is a :class:`~graph_evt_agent.procedure.ProcedureSpec`: the same ten steps, with the indicator, the
threshold and the event rule chosen for the system. Parameters are the frozen ones of the dissertation examples.
"""
from __future__ import annotations

from .procedure import ProcedureSpec, Step

GAMMAS = (0.9, 0.95, 0.97, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999)

# ------------------------------------------------------------------------------------------------ engine
CMAPSS_SENSORS = ("s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21")
CMAPSS_NAMES = {"s2": "T24", "s3": "T30", "s4": "T50", "s7": "P30", "s8": "Nf", "s9": "Nc", "s11": "Ps30", "s12": "phi",
                "s13": "NRf", "s14": "NRc", "s15": "BPR", "s17": "htBleed", "s20": "W31", "s21": "W32"}
CMAPSS_MODULES = {"s2": "LPC", "s3": "HPC", "s4": "LPT", "s7": "HPC", "s8": "Fan", "s9": "HPC", "s11": "HPC",
                  "s12": "Burner", "s13": "Fan", "s14": "HPC", "s15": "Fan", "s17": "HPC", "s20": "HPT", "s21": "LPT"}
CMAPSS_MODULE_LINKS = (("Fan", "LPC"), ("LPC", "HPC"), ("HPC", "Burner"), ("Burner", "HPT"), ("HPT", "LPT"),
                       ("LPT", "Fan"), ("HPC", "HPT"))


def engine_cmapss(background: int = 60, block: int = 3, healthy: int = 30, critical: int = 30,
                  gamma_gev: float = 0.99, where: bool = True) -> ProcedureSpec:
    """One engine run to failure, ``X`` = ``[cycle, sensor]`` of the 14 informative sensors.

    "When": Mahalanobis distance from the first ``background`` cycles (Ledoit–Wolf); GEV on block maxima of
    ``block`` cycles, γ 0.99, 2 blocks in a row; POT, u 0.8, γ 0.999, 3 cycles in a row. Healthy check: indicator and
    thresholds on cycles 1–``healthy``, alarms counted up to the background end. "Where": per sensor, standard z
    against the background; latency, footprint over the last ``critical`` cycles, residual z; the module graph.
    """
    groups = [CMAPSS_MODULES[s] for s in CMAPSS_SENSORS]
    S = Step
    steps = (
        S("data.range", "bg", params={"stop": background}),
        S("indicator.mahalanobis", "hi", ("X", "bg"), why="joint state of all sensors against the healthy background"),
        S("threshold.gev_block", "gev", inputs={"series": "hi"},
          params={"background": background, "block": block, "gamma": gamma_gev, "sidak": False},
          why="block maxima of a slowly drifting indicator"),
        S("events.alarms", "alarms_gev", ("hi", "gev.thresholds.series"), params={"run": 2, "block": block, "start": background}),
        S("data.slice", "hi_bg", ("hi",), params={"stop": background}),
        S("threshold.pot", "pot", ("hi_bg",), params={"u_q": 0.8, "gamma": 0.999}),
        S("events.alarms", "alarms_pot", ("hi", "pot.0"), params={"run": 3, "start": background}),
        # healthy check: everything fitted on cycles 1–30, alarms counted on 31–60
        S("data.range", "bg_h", params={"stop": healthy}),
        S("indicator.mahalanobis", "hh", ("X", "bg_h")),
        S("data.slice", "hh_t", ("hh",), params={"stop": background}),
        S("threshold.gev_block", "gev_h", inputs={"series": "hh_t"},
          params={"background": healthy, "block": block, "gamma": gamma_gev, "sidak": False}),
        S("events.alarms", "fa_gev", ("hh_t", "gev_h.thresholds.series"), params={"run": 2, "block": block, "start": healthy}),
        S("data.slice", "hh_b", ("hh",), params={"stop": healthy}),
        S("threshold.pot", "pot_h", ("hh_b",), params={"u_q": 0.8, "gamma": 0.999}),
        S("events.alarms", "fa_pot", ("hh_t", "pot_h.0"), params={"run": 3, "start": healthy}),
    )
    where_steps = (
        S("scale.standard_z", "Z", ("X", "bg")),
        S("where.latency", "latency", ("Z",), params={"background": background, "block": block, "gamma": 0.99,
                                                       "run": 3, "relative_to_end": True}),
        S("where.thresholds", "unit_thr", ("Z", "bg"), params={"u_q": 0.9, "gamma": 0.99}),
        S("data.rows", "last", params={"start": -critical}),
        S("data.rows", "pre", params={"stop": background}),
        S("where.footprint", "footprint", ("Z", "unit_thr", "last")),
        S("where.residual_z", "residual_z", ("Z", "last", "pre")),
        S("where.agreement", "rho", ("footprint", "residual_z")),
        S("graph.groups", "A", params={"groups": groups, "links": CMAPSS_MODULE_LINKS}),
        S("where.cascade", "cascade", ("latency", "A"), inputs={"groups": {"=": groups}}),
    )
    outputs = {"alarms_gev": "alarms_gev", "alarms_pot": "alarms_pot", "fa_gev": "fa_gev", "fa_pot": "fa_pot",
               "indicator": "hi", "threshold_gev": "gev.thresholds.series", "threshold_pot": "pot.0"}
    if where:
        steps += where_steps
        outputs |= {"latency": "latency", "footprint": "footprint", "residual_z": "residual_z", "rho": "rho",
                    "cascade": "cascade", "adjacency": "A"}
    return ProcedureSpec("engine_cmapss", steps, background, "cycle", outputs,
                         "C-MAPSS turbofan: approach to failure as an extreme event of the joint sensor state.")


# ------------------------------------------------------------------------------------------------ market
def market_sp500(n_days: int, episodes: dict[str, tuple[int, int]], background: int = 500,
                 min_sector: int = 10, pre_window: int = 60, gammas: tuple[float, ...] = GAMMAS) -> ProcedureSpec:
    """Daily log returns ``R`` = ``[day, stock]`` and the stocks' ``sectors``.

    "When": L = −mean return (common mode); POT over the first ``background`` days, u 0.9, γ 0.998, r 1; weekly GEV
    (block 5, γ 0.99); declustering; observed against expected over a γ grid. "Where", for each episode
    ``{name: (pre_end_index, peak_index)}``: footprint (share of a sector's stocks over their own POT threshold on the
    peak day) and residual z beyond the market mode (β and sd over the ``pre_window`` days ending at ``pre_end``).
    """
    S = Step
    n_test = n_days - background
    steps = [
        S("indicator.common_mode", "L", ("R",), params={"sign": -1.0}, why="the loss shared by the whole market"),
        S("data.slice", "L_bg", ("L",), params={"stop": background}),
        S("data.slice", "L_test", ("L",), params={"start": background}),
        S("threshold.pot", "pot", ("L_bg",), params={"u_q": 0.9, "gamma": 0.998}),
        S("events.exceedances", "extreme_days", ("L", "pot.0"), params={"start": background}),
        S("events.decluster", "clusters", ("extreme_days",), params={"expected": (1 - 0.998) * n_test}),
        S("threshold.gev_block", "gev_week", inputs={"series": "L"},
          params={"background": background, "block": 5, "gamma": 0.99, "sidak": False}),
        S("events.exceedances", "extreme_weeks", ("L", "gev_week.thresholds.series"), params={"block": 5, "start": background}),
        S("calibration.exceedance_curve", "curve", ("L_bg", "L_test"), params={"gammas": gammas, "u_q": 0.9}),
        S("data.negate", "losses", ("R",)),
        S("data.range", "bg", params={"stop": background}),
        S("where.thresholds", "unit_thr", ("losses", "bg"), params={"u_q": 0.9, "gamma": 0.99}),
    ]
    outputs = {"extreme_days": "extreme_days", "threshold": "pot.0", "clusters": "clusters",
               "extreme_weeks": "extreme_weeks", "curve": "curve"}
    for name, (pre_end, peak) in episodes.items():
        e = name.replace("-", "_")
        steps += [
            S("where.footprint", f"foot_{e}", ("losses", "unit_thr"), inputs={"window": {"=": peak}}),
            S("data.group_mean", f"foot_sector_{e}", (f"foot_{e}", "sectors"), params={"min_size": min_sector}),
            S("data.rows", f"pre_{e}", params={"start": pre_end - pre_window + 1, "stop": pre_end + 1}),
            S("where.residual_z", f"rz_{e}", ("R",), inputs={"event": {"=": peak}, "pre": f"pre_{e}"},
              params={"change": "level", "sign": -1.0}),
            S("data.group_mean", f"rz_sector_{e}", (f"rz_{e}", "sectors"), params={"min_size": min_sector}),
            S("where.agreement", f"rho_{e}", (f"foot_sector_{e}", f"rz_sector_{e}")),
        ]
        outputs |= {f"footprint {name}": f"foot_sector_{e}", f"residual_z {name}": f"rz_sector_{e}", f"rho {name}": f"rho_{e}"}
    return ProcedureSpec("market_sp500", tuple(steps), background, "trading day", outputs,
                         "S&P 500: a day of extreme market loss as an extreme event of the common mode.")


# ------------------------------------------------------------------------------------------------ brain
RHYTHM_BANDS = {"delta": (1, 3), "theta": (4, 7), "alpha": (8, 12), "beta": (13, 30), "gamma": (31, 45)}


def brain_scalp_eeg(fs: int, groups: list[list[int]], background: int = 3600, rescue: bool = True,
                    reference_storage: bool = True) -> ProcedureSpec:
    """Scalp EEG ``x`` = ``[channel, sample]`` at ``fs`` Hz (one point = one second); ``groups`` = channel indices of
    the left and right hemispheres for the synchrony (rescue) path.

    Main path: 8 indicator families per channel (DWT energy 8–16, 4–8, 2–4 Hz; θ/α/β rhythm peak; DFA F and α) →
    robust z against the clean background → minus the recent past (300 points, blocks of 10) → means over 10 and 30
    points → median over channels → GEV on clean background block maxima (block = window), γ 0.99 split over the 16
    series (Šidák) → 10 points in a row, gap 10. Rescue path: Kuramoto R(t) of the 8–16 Hz rhythm per hemisphere, the
    same chain, 4 series; its events are kept only where the main path is silent.

    ``reference_storage=True`` rounds the intermediate features to the precision in which the reference stored them
    (log spectrum float16, wavelet and DFA float32), so the run reproduces the frozen results exactly.
    """
    S = Step
    f16, f32 = ("float16", "float32") if reference_storage else ("float64", "float64")
    dec, frame = 4, fs // 4
    windows = (10, 30)
    gev = {"background": background, "gamma": 0.99, "sidak": True, "skip": 300}
    filt = {"fs": float(fs), "low": 1.0, "high": 45.0, "order": 4, "notch": 50.0, "notch_q": 30.0, "decimate": dec}
    steps = [
        # step 1: indicators
        S("signal.bandpass", "y", ("x",), params=filt | {"chunk": 300 * fs, "pad": 10 * fs},
          why="1–45 Hz band, 50 Hz notch, zero phase; 128 Hz"),
        S("data.slice", "x_ar", ("x",), params={"stop": 610 * fs, "axis": 1}),
        S("signal.bandpass", "y_ar_full", ("x_ar",), params=filt),
        S("data.slice", "y_ar", ("y_ar_full",), params={"stop": 600 * frame, "axis": 1}),
        S("signal.ar_fit", "coef", ("y_ar",), params={"order": 8}, why="whitening model from the first 600 points"),
        S("signal.ar_innovations", "e", ("y", "coef")),
        S("indicator.dfa", ("dfa_F", "dfa_alpha"), ("e",),
          params={"frame": frame, "window": 4, "scales": (4, 8, 16, 32, 64, 128), "min_start": 8, "dtype": f32},
          why="scaling of the whitened signal in a causal 4-point window"),
        S("indicator.wavelet_energy", "wabs", ("y",),
          params={"frame": frame, "wavelet": "db2", "levels": 6, "keep": 6, "scale": "log10", "dtype": f32},
          why="band energy: DWT details 8–16, 4–8, 2–4 Hz are levels 3–5"),
        S("indicator.log_spectrum", ("logspec", "freqs"), ("x",), params={"frame": fs, "fs": float(fs), "dtype": f16}),
        S("indicator.rhythm_peak", "rhythm", ("logspec", "freqs"), params={"bands": RHYTHM_BANDS, "smooth": 5},
          why="how much a band's peak stands above the spectrum of the same channel"),
        # step 2: clean background
        S("data.hstack", "art_features", inputs={"arrays": ["rhythm", "dfa_F", "dfa_alpha"]}),
        S("background.artifact_mask", "art", ("art_features",), params={"background": background}),
        S("data.clean_rows", "clean", ("art",)),
        # steps 3–6: main path
        S("data.bundle", "families", inputs={"items": {
            "WABS_L3": "wabs[:, :, 2]", "WABS_L4": "wabs[:, :, 3]", "WABS_L5": "wabs[:, :, 4]",
            "rhythm_theta": "rhythm[:, :, 1]", "rhythm_alpha": "rhythm[:, :, 2]", "rhythm_beta": "rhythm[:, :, 3]",
            "DFA_F": "dfa_F", "DFA_alpha": "dfa_alpha"}}),
        S("scale.robust_z", "z", ("families", "clean"), params={"sided": "one", "fill_nan": 0.0}),
        S("scale.recent_past", "zl", ("z",), params={"block": 10, "span": 300, "min_blocks": 6},
          why="a seizure is extreme against the recent past, not against the first hour"),
        S("smooth.trailing_mean", "zs", ("zl",), params={"windows": windows}),
        S("aggregate.over_units", "main", ("zs",), params={"how": "median"},
          why="an artifact on a few channels must not trigger"),
        S("threshold.gev_block", "gev_main", inputs={"series": "main", "mask": "art"}, params=gev),
        S("events.any_above", "over_main", ("main", "gev_main.thresholds"), params={"skip": 300}),
        S("events.runs", "events_main", ("over_main",), params={"run": 10, "gap": 10}),
    ]
    outputs = {"events_main": "events_main", "thresholds_main": "gev_main.thresholds", "art": "art"}
    if rescue:
        steps += [
            S("indicator.kuramoto_order", "R", ("x",), params={
                "fs": float(fs), "groups": groups, "freqs": (11.3,), "cycles": 6.0, "frame": frame, "decimate": dec,
                "low": 1.0, "high": 45.0, "order": 4, "notch": 50.0, "notch_q": 30.0, "chunk": 600 * fs, "pad": 10 * fs,
                "dtype": f32},
              why="phase synchrony of the 8–16 Hz rhythm over a hemisphere"),
            S("data.bundle", "sync", inputs={"items": {"L 8-16 Hz": "R[:, 0, 0]", "R 8-16 Hz": "R[:, 1, 0]"}}),
            S("scale.robust_z", "sz", ("sync", "clean"), params={"sided": "one", "fill_nan": None}),
            S("scale.recent_past", "szl", ("sz",), params={"block": 10, "span": 300, "min_blocks": 6}),
            S("smooth.trailing_mean", "szs", ("szl",), params={"windows": windows}),
            S("threshold.gev_block", "gev_sync", inputs={"series": "szs", "mask": "art"}, params=gev),
            S("events.any_above", "over_sync", ("szs", "gev_sync.thresholds"), params={"skip": 300}),
            S("events.runs", "events_sync", ("over_sync",), params={"run": 10, "gap": 10}),
            S("events.rescue", "kept", ("events_main", "events_sync"), params={"separation": 10},
              why="synchrony counts only where the main path is silent"),
            S("data.merge_events", "events", ("events_main", "kept")),
        ]
        outputs |= {"events": "events", "events_sync": "events_sync", "rescued": "kept",
                    "thresholds_sync": "gev_sync.thresholds"}
    else:
        outputs["events"] = "events_main"
    return ProcedureSpec("brain_scalp_eeg", tuple(steps), background, "second",
                         outputs | {"main": "main", "sync": "szs"} if rescue else outputs | {"main": "main"},
                         "Scalp EEG: seizure onset as an extreme event of rhythm, band energy, scaling and synchrony.")
