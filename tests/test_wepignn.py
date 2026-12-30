"""Fast checks on small farms. Those that need the published models or the COREWIND model run only if WEPIGNN_MODELS or WEMLP_MODEL is set."""
import json
import os
from collections import Counter

import numpy as np
import pytest
from wemlp import turbine

from wepignn import campaign, conformal, design, graph, model, verify

DESIGNS = design.catalogue()
NODE = ["u_eff_bg", "ti_eff_gcl", "mp_surge_wmz", "mp_yaw_wmz"]
REFERENCE_NODE = [8.70216, 0.166621, 13.9802, -0.358168]
REFERENCE_TENSION = [3.93828, 2.16105, 2.56121]
REFERENCE_LOADS = [191.441, 53.8124, 78.5449]


def farm(turbines=range(9), roll=0):
    pos, lines = (v[list(turbines)] for v in DESIGNS["co_design_balanced"])
    pos, x = design.wind_frame(pos, np.roll(lines, roll, 1), 270.0)
    return graph.features(pos, np.array(turbine.features(11.0, 0.0, 12.69)), x)


@pytest.fixture(scope="module")
def whole():
    return farm()


@pytest.fixture(scope="module", params=[False, True], ids=["node MLP", "graph network"])
def net(request, whole):
    """Network after two epochs on artificial loads."""
    y = np.concatenate([whole["prior"]["d19_wake"]] * 2) * np.random.default_rng(0).uniform(0.9, 1.1, (18, 12))
    return model.Network(model.train(graph.tensors(graph.join([whole, whole]), request.param), y, request.param, seeds=(1,), epochs=2))


def test_physical_features_of_a_waked_turbine(whole):
    np.testing.assert_allclose([whole["node"][k][6] for k in NODE], REFERENCE_NODE, rtol=1e-4)
    np.testing.assert_allclose(whole["static"]["wake_T_tot_mn"][6], REFERENCE_TENSION, rtol=1e-4)
    np.testing.assert_allclose(whole["prior"]["d19_wake"][6, 6:9], REFERENCE_LOADS, rtol=1e-3)


def test_order_of_turbines_and_lines_does_not_matter(whole, net):
    y, order = net(whole), [4, 0, 8, 2, 6, 1, 7, 3, 5]
    np.testing.assert_allclose(net(farm(order)), y[order], rtol=2e-3, atol=2e-3)
    rolled = net(farm(roll=1))
    np.testing.assert_allclose(rolled[:, 6:9], np.roll(y[:, 6:9], 1, 1), rtol=2e-3)
    np.testing.assert_allclose(rolled[:, :6], y[:, :6], rtol=2e-3)


def test_campaign_plan():
    cases = campaign.plan()
    assert Counter(c["split"] for c in cases) == dict(train=320, val=40, test=40, ref_train=96, ref_val=12, ref_test=12, replicates=8, test_n=8)
    assert (cases[0]["id"], cases[0]["ws"], cases[0]["seed"], cases[0]["positions"][0]) == (60, 12.16, 1464785662, [735.5, -2154.7])
    folds = campaign.folds([c for c in cases if c["split"].removeprefix("ref_") in ("train", "val")])
    assert sorted(np.bincount(folds)) == [93, 93, 94, 94, 94]


def test_clearances_of_the_final_designs():
    crossings, anchors, line = design.clearance(*DESIGNS["rotated_52_dff3"])
    assert crossings == 0 and anchors == pytest.approx(165.79, abs=0.01) and line == pytest.approx(88.30, abs=0.01)
    assert design.geometry(*DESIGNS["rotated_52_dff3"])[0] == 0 and design.geometry(*DESIGNS["co_design_balanced_dff3"])[0] > 0


def test_damage_grows_with_the_cube_of_the_load():
    lines, d = DESIGNS["grid"][1][:1], 0.1902
    area = 0.5 * np.pi * (d * 1e3) ** 2                                              # mm2
    expected = 25 * 365.25 * 86400 * (100e3 / area) ** 3 / 6e10
    one, two = (design.damage(np.full((1, 1, 3), v), lines, np.ones(1))[0, 0] for v in (100.0, 200.0))
    assert one == pytest.approx(expected, rel=1e-6) and two == pytest.approx(8.0 * one)


def test_paired_comparison_of_two_designs():
    rng, lines, a, b = np.random.default_rng(0), DESIGNS["grid"][1], {}, {}
    for cell in [(8.8, 0.0), (11.0, 225.0), (13.5, 270.0)]:
        for seed in range(3):
            load, power = rng.uniform(80.0, 120.0, (9, 3)), rng.uniform(9e4, 1e5)
            for runs, factor in ((a, 0.8), (b, 1.0)):
                runs.setdefault(cell, {})[seed] = dict(lines=lines, load=factor * load, power=power, utilization=0.1, offset=20.0, pitch=5.0)
    r = verify.compare(a, b, 1)
    assert r["pairs"] == 9 and r["ratio"] == pytest.approx(0.8 ** 3) and r["gain"] == pytest.approx(0.0)
    assert r["p_lower"] < 1e-3 and r["p_equivalent"] < 1e-3
    assert verify.summary(a)["damage"] == pytest.approx(0.8 ** 3 * verify.summary(b)["damage"])


def test_intervals_cover_new_values():
    rng = np.random.default_rng(0)
    truth = np.exp(rng.normal(4.0, 0.5, (4000, 12)))
    members = truth[..., None] * np.exp(rng.normal(0.0, 0.1, (4000, 12, 2)))
    pred, slack, old = members.mean(-1), rng.random((4000, 3)) < 0.3, slice(0, 2000)
    c = conformal.fit(truth[old], pred[old], members[old], slack[old], 0.9)
    low, high, upper = conformal.interval(c, pred[2000:], members[2000:], slack[2000:])
    assert ((truth[2000:] >= low) & (truth[2000:] <= high)).mean() == pytest.approx(0.9, abs=0.02)
    assert (truth[2000:] <= upper).mean() == pytest.approx(0.9, abs=0.02)


@pytest.mark.skipif("WEPIGNN_MODELS" not in os.environ, reason="WEPIGNN_MODELS is not set")
def test_published_models_reproduce_the_thesis():
    assess = design.Assessor(os.environ["WEPIGNN_MODELS"])
    for name, energy, d95 in (("grid", 623.95, 1.014), ("co_design_balanced", 696.80, 0.814)):
        r = assess(DESIGNS[name])
        assert r["aep"] == pytest.approx(energy, abs=0.01) and r["d95"] == pytest.approx(d95, abs=0.001)


@pytest.mark.skipif("WEMLP_MODEL" not in os.environ, reason="WEMLP_MODEL is not set")
def test_input_files_of_a_farm(tmp_path):
    pytest.importorskip("rosco")
    from wepignn import fastfarm
    c = campaign.site_runs("rotated_52_dff3", *DESIGNS["rotated_52_dff3"], 1)[0]
    fastfarm.write(c, tmp_path)
    run = json.loads((tmp_path / "run.json").read_text())
    assert len(list(tmp_path.glob("T*.fst"))) == 9 and all(38 <= n <= 42 for t in run["segments"] for n in t)
    assert "9 NumTurbines" in (tmp_path / "FF.fstf").read_text() and str(c["seed"]) in (tmp_path / "wind/Low.inp").read_text()
