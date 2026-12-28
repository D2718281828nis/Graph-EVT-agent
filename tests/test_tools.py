"""Tools of the agent: schemas, determinism and the mathematical properties each one promises (synthetic data only)."""
import numpy as np
import pytest
from scipy import stats

from graph_evt_agent.onset import _window_statistic
from graph_evt_agent.synthetic import make_propagation_episode
from graph_evt_agent.temporal import _dwt_energies
from graph_evt_agent.tools import Param, Tool, ToolRegistry, default_registry
from graph_evt_agent.tools import indicators as I
from graph_evt_agent.tools import processing as P
from graph_evt_agent.tools import where as W

RNG = np.random.default_rng(7)


# ---------------------------------------------------------------------------------------------------- registry
def test_every_tool_is_described_and_validates_its_defaults():
    R = default_registry()
    assert len(R.names()) >= 50
    steps = {t["step"] for t in R.describe()}
    assert steps == set(range(10))
    for tool in R.list():
        assert tool.summary and tool.outputs
        for name, p in tool.params.items():
            if not p.required:
                p.check(name, p.default)


def test_registry_rejects_unknown_and_out_of_range_parameters():
    R = default_registry()
    with pytest.raises(ValueError, match="unknown parameter"):
        R.get("threshold.pot").validate({"quantile": 0.9})
    with pytest.raises(ValueError, match="above"):
        R.get("threshold.pot").validate({"gamma": 1.5})
    with pytest.raises(ValueError, match="not one of"):
        R.get("aggregate.over_units").validate({"how": "mode"})
    with pytest.raises(KeyError):
        R.get("indicator.fourier_magic")


def test_registry_traces_calls_without_copying_data():
    R = ToolRegistry()
    R.register(Tool("demo.double", 1, "twice x", lambda x, k=2: k * x, ("x",), "array", {"k": Param("int", 2)}))
    out = R.call("demo.double", np.ones(5), k=3)
    assert np.allclose(out, 3)
    call = R.trace[-1]
    assert call.name == "demo.double" and call.params == {"k": 3} and "array[5]" in call.inputs["arg0"]
    with pytest.raises(ValueError):
        R.register(Tool("demo.double", 1, "again", lambda x: x, ("x",), "array"))


def test_tools_are_deterministic():
    R = default_registry()
    x = RNG.normal(size=(500, 4))
    a = R.call("background.artifact_mask", x, background=400)
    b = R.call("background.artifact_mask", x, background=400)
    assert np.array_equal(a, b)
    t1 = R.call("threshold.gev_block", {"s": x[:, 0]}, background=400, block=10, gamma=0.99)
    t2 = R.call("threshold.gev_block", {"s": x[:, 0]}, background=400, block=10, gamma=0.99)
    assert t1 == t2


# ---------------------------------------------------------------------------------------------------- thresholds
@pytest.mark.parametrize("gamma", [0.95, 0.99])
def test_pot_level_is_exceeded_with_probability_one_minus_gamma(gamma):
    rng = np.random.default_rng(1)
    thr, xi = P.pot_threshold(rng.standard_t(5, 20000), 0.9, gamma)
    fresh = rng.standard_t(5, 200000)
    rate = (fresh > thr).mean()
    lo, hi = stats.binomtest(int(rate * len(fresh)), len(fresh)).proportion_ci(0.999)
    assert abs(rate - (1 - gamma)) < 0.25 * (1 - gamma) or lo <= 1 - gamma <= hi
    assert np.isfinite(xi)


def test_pot_falls_back_to_the_empirical_quantile():
    x = np.r_[np.zeros(95), np.ones(5)]          # the excesses over u are all equal: no GPD fit
    thr, _xi = P.pot_threshold(x, 0.8, 0.99)
    assert np.isfinite(thr)


def test_gev_block_level_matches_its_definition():
    rng = np.random.default_rng(2)
    maxima = stats.genextreme.rvs(-0.1, loc=2, scale=0.5, size=400, random_state=rng)
    thr, xi = P.gev_threshold(maxima, 0.99)
    assert abs(stats.genextreme.cdf(thr, -0.1, 2, 0.5) - 0.99) < 0.01
    assert abs(xi - 0.1) < 0.1


def test_block_maxima_drop_artifact_blocks_and_the_startup():
    x = np.arange(100.0)
    mask = np.zeros(100, bool)
    mask[25] = True
    bm = P.block_maxima(x, 10, 100, mask, skip=10)
    assert list(bm) == [19, 39, 49, 59, 69, 79, 89, 99]


def test_sidak_and_run_probability_match_monte_carlo():
    assert P.sidak(0.99, 16) ** 16 == pytest.approx(0.99)
    rng = np.random.default_rng(3)
    p, n, r = 0.2, 10, 2
    sims = rng.random((40000, n)) < p
    mc = np.mean([any(row[i] and row[i + 1] for i in range(n - 1)) for row in sims])
    assert P.run_probability(p, n, r) == pytest.approx(mc, abs=0.01)


# ---------------------------------------------------------------------------------------------------- scaling and events
def test_recent_past_never_uses_the_current_block():
    z = np.zeros(400)
    z[200:210] = 50.0                              # a spike in block 20
    out = P.recent_past(z, block=10, span=300, min_blocks=6)
    assert np.allclose(out[200:210], 50.0)         # its own reference is still the quiet past
    assert np.allclose(P.recent_past(np.ones((100, 2)), 10, 300, 6), 0.0)


def test_robust_z_and_trailing_mean():
    x = np.r_[RNG.normal(size=1000), 10.0]
    z = P.robust_z(x[:, None], slice(0, 1000), sided="one")[:, 0]
    assert z[-1] > 8
    assert np.allclose(P.trailing_mean(np.arange(10.0), 3)[2:], np.arange(1.0, 9.0))


def test_runs_merge_and_rescue_never_overlaps_the_primary_path():
    m = np.zeros(100, bool)
    m[10:22] = m[25:40] = m[80:83] = True
    assert P.runs(m, 10, gap=0) == [(10, 22), (25, 40)]
    assert P.runs(m, 10, gap=5) == [(10, 40)]
    primary = [(10, 40)]
    secondary = [(5, 12), (45, 60), (60, 70), (90, 99)]
    kept = P.rescue(primary, secondary, separation=10)
    assert kept == [(60, 70), (90, 99)]
    for a, b in kept:
        assert all(b + 10 <= c or a >= d + 10 for c, d in primary)


def test_alarms_on_block_maxima():
    x = np.zeros(60)
    x[30:40] = 5.0
    assert P.alarms(x, 1.0, run=2, block=3, start=0) == [30]          # one alarm per run
    assert P.exceedances(x, 1.0, block=1, start=35) == [35, 36, 37, 38, 39]


# ---------------------------------------------------------------------------------------------------- indicators
def test_kuramoto_order_is_one_for_locked_phases_and_small_for_independent_ones():
    fs, n = 128.0, 128 * 40
    t = np.arange(n) / fs
    locked = np.vstack([np.sin(2 * np.pi * 11.3 * t + 0.1 * k) for k in range(6)])
    noise = np.random.default_rng(4).normal(size=(6, n))
    R1 = I.kuramoto_order(locked, fs, [list(range(6))], (11.3,), frame=128, decimate=1, notch=None)
    R0 = I.kuramoto_order(noise, fs, [list(range(6))], (11.3,), frame=128, decimate=1, notch=None)
    assert R1[5:-5].mean() > 0.95
    assert R0[5:-5].mean() < 0.6 and R0[5:-5].mean() > 1 / np.sqrt(6) * 0.5


def test_wavelet_and_dfa_tools_agree_with_the_library_functions():
    y = RNG.normal(size=(3, 128 * 20))
    w = I.wavelet_energy(y, 128, levels=6, keep=6, scale="relative")
    rows = y[1, 128 * 5: 128 * 6][None, :]
    en, _ = _dwt_energies(rows.T, "db2", 6)
    d = np.maximum(en[:, :6], 1e-12)
    assert np.allclose(w[5, 1], (d / d.sum())[0])
    F, A = I.dfa_window(y, 128, window=4, scales=(4, 8, 16, 32, 64, 128), min_start=8)
    assert np.isnan(F[:4]).all() and np.isfinite(F[4:]).all()
    _, alpha, stat = _window_statistic(y[2, 128 * 6: 128 * 10][None, :], (4, 8, 16, 32, 64, 128), "fluctuation")
    assert F[9, 2] == pytest.approx(stat[0, 0]) and A[9, 2] == pytest.approx(alpha[0])
    assert 0.3 < np.nanmedian(A) < 0.7                     # white noise: α ≈ 0.5


def test_ledoit_wolf_matches_its_reference_values():
    X = np.random.default_rng(5).normal(size=(200, 6)) @ np.diag([1, 2, 3, 1, 1, 0.5])
    cov, shrink = I.ledoit_wolf(X)
    assert 0 <= shrink <= 1
    emp = np.cov(X.T, bias=True)
    mu = np.trace(emp) / 6
    assert np.allclose(cov, (1 - shrink) * emp + shrink * mu * np.eye(6))
    d = I.mahalanobis(X, np.arange(200))
    assert d.shape == (200,) and (d >= 0).all()


def test_spectrum_and_rhythm_peak_find_an_alpha_rhythm():
    fs = 256
    t = np.arange(fs * 30) / fs
    x = np.vstack([np.sin(2 * np.pi * 10 * t), np.random.default_rng(6).normal(size=len(t))])
    logspec, freqs = I.log_spectrum(x, fs, fs, 1, 64)
    peaks = I.rhythm_peak(logspec, freqs, {"theta": (4, 7), "alpha": (8, 12)})
    assert peaks[10, 0, 1] > peaks[10, 0, 0] + 3            # the sine channel: alpha far above theta
    assert abs(peaks[10, 1, 1]) < 2


# ---------------------------------------------------------------------------------------------------- where and graphs
def test_where_measures_point_to_the_source_of_a_propagating_event():
    ep = make_propagation_episode(n_channels=6, source=2, seed=1, baseline_size=400)
    Z = P.robust_z(ep.values, slice(0, 400))
    lat = W.unit_latency(Z, 400, block=3, gamma=0.99, run=2)
    assert np.nanargmin(lat) == 2
    A = np.eye(6, dtype=bool) | np.roll(np.eye(6, dtype=bool), 1, 1) | np.roll(np.eye(6, dtype=bool), -1, 1)
    cas = W.cascade(lat, A)
    assert cas["order"][0] == 2 and 2 in cas["sources"]
    thr = W.unit_thresholds(Z, slice(0, 400))
    foot = W.footprint(Z, thr, slice(420, 440))
    assert foot[2] == foot.max()


def test_residual_z_removes_the_common_mode():
    rng = np.random.default_rng(8)
    common = rng.normal(size=300)
    V = np.outer(common, np.ones(5)) + 0.1 * rng.normal(size=(300, 5))
    V[250:, 3] += 2.0                                           # only unit 3 moves beyond the common mode
    rz = W.residual_z(V, slice(250, 300), slice(0, 200))
    assert np.argmax(rz) == 3 and rz[3] > 10 and np.abs(np.delete(rz, 3)).max() < rz[3] / 3
    s = W.sign_test(np.array([0.5, 0.2, -0.1, 0.4, 0.3]))
    assert s["positive"] == 4 and s["events"] == 5


def test_structural_graphs():
    A = W.scalp_adjacency(["F3", "Fz", "O1", "O2"])
    assert A[0, 1] and not A[0, 2]
    G = W.group_adjacency(["a", "a", "b", "c"], [("a", "b")])
    assert G[0, 1] and G[0, 2] and not G[0, 3]
    assert W.hemisphere("T3") == "L" and W.hemisphere("T4") == "R" and W.hemisphere("Cz") == "Z"


def test_graph_methods_refuse_fewer_samples_than_nodes():
    R = default_registry()
    with pytest.raises(ValueError, match="T = 20 < N = 30"):
        R.call("graph.build", RNG.normal(size=(20, 30)), method="partial")
    g = R.call("graph.build", RNG.normal(size=(200, 5)), method="corr")
    assert g.adjacency.shape == (5, 5)


def test_graph_value_rule_needs_all_three_conditions():
    rng = np.random.default_rng(9)
    empty = 0.8 + 0.01 * rng.normal(size=(3, 5))
    better = empty + 0.05
    v = W.graph_value(better, empty, test_train_ratio=0.25)
    assert v["graph_has_value"] and v["a_mean_gain"] and v["b_every_seed"] and v["c_significant"]
    mixed = empty + np.array([[0.05], [0.05], [-0.01]])
    assert not W.graph_value(mixed, empty, 0.25)["b_every_seed"]
    with pytest.raises(ValueError):
        W.graph_value(better[:, :4], empty, 0.25)


def test_gnn_is_always_fitted_with_its_empty_graph_pair():
    from graph_evt_agent.learning import GraphEpisode
    R = default_registry()
    eps = []
    for s in range(4):
        ep = make_propagation_episode(n_channels=5, source=s % 5, seed=s, baseline_size=200, length=300)
        feats = np.column_stack([np.abs(ep.values[200:230]).max(0), np.abs(ep.values[200:230]).mean(0)])
        eps.append(GraphEpisode(feats, np.ones((5, 5), bool), s % 5))
    models = R.call("model.gnn_gat", eps, np.ones((5, 5), bool), epochs=5)
    assert set(models) == {"graph", "empty"}
    imp = R.call("model.occlusion", models["graph"], eps[0].features, np.ones((5, 5), bool), None)
    assert len(imp) == 5
