"""Farm simulations: the random farms of the campaign, the runs of the final designs, mooring draws and cross-validation folds."""
import math
import random

import numpy as np
from scipy.spatial.distance import pdist
from wemlp.cases import C as SINGLE, draw_design
from wemlp.mooring import BASE, lines, moordyn_file, slack_factor, static_state
from wemlp.turbine import median_sea, sea_state

from . import CFG

C, V, D = CFG["campaign"], CFG["verification"], CFG["farm"]["rotor_diameter"]


def rotated(pos, angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([(c * x - s * y, s * x + c * y) for x, y in pos])


def row(rng, n, along, across):
    """n turbines with random steps downstream and across the wind, in rotor diameters."""
    return np.cumsum([(0.0, 0.0)] + [(rng.uniform(*along), rng.uniform(*across)) for _ in range(n - 1)], 0)


def grid(nx, ny, sx, sy, stagger=0.0):
    """Centred grid, row by row; every second row is shifted by `stagger`."""
    return np.array([((ix - (nx - 1) / 2) * sx + stagger * (iy % 2), (iy - (ny - 1) / 2) * sy) for iy in range(ny) for ix in range(nx)])


def random_grid(rng, nx, ny):
    """Grid with random spacing and rotation, partly with staggered rows and displaced turbines, in rotor diameters."""
    g = C["grid"]
    sx, sy = rng.uniform(*g["spacing"], 2)
    pos = grid(nx, ny, sx, sy, 0.5 * sx * (rng.random() < g["staggered"]))
    jitter, angle = rng.choice(g["jitter"], p=g["jitter_share"]), rng.uniform(0.0, 360.0)
    while jitter:
        r, a = rng.random((nx * ny, 2)).T
        moved = pos + (jitter * np.sqrt(r) * np.array([np.cos(2 * math.pi * a), np.sin(2 * math.pi * a)])).T
        if pdist(moved).min() >= g["min_spacing"]:
            return rotated(moved, angle)
    return rotated(pos, angle)


def waves(ws, level, swell=0.0):
    """Sea state between the low (0) and the high one (1) of the wind speed; too steep waves get a longer period."""
    (h0, t0), (h1, t1) = sea_state(ws, 0), sea_state(ws, 2)
    hs = round((h0 + level * (h1 - h0)) * 20) / 20
    tp = round(max(t0 + level * (t1 - t0) + swell, 4.0) * 10) / 10
    while 2.0 * math.pi * hs / (9.80665 * tp ** 2) > C["max_steepness"]:
        tp = round(tp + 0.1, 1)
    return dict(hs=hs, tp=tp)


def weather(rng):
    (low, middle, high), share, u = C["wind_speed"], C["low_wind_share"], rng.random()
    ws = low + (middle - low) * u / share if u < share else middle + (high - middle) * (u - share) / (1.0 - share)
    ws, ti = round(ws, 2), round(rng.uniform(*C["turbulence"]), 1)
    return dict(ws=ws, wd=0.0, ti=ti) | waves(ws, rng.random(), rng.uniform(*C["swell"]))


def seeds(rng, n):
    return rng.integers(1, 2 ** 31 - 1, n).tolist()


def case(pos, seed, wave_seeds, **values):
    """One simulation; `box` holds the positions that span the large wind box, `wide` widens the boxes at the turbines."""
    pos = [[round(v, 1) for v in p] for p in np.asarray(pos).tolist()]
    start = np.random.default_rng(seed).integers(0, 360, len(pos)).tolist()
    return dict(positions=pos, box=pos, seed=seed, wave_seeds=wave_seeds, azimuth=start, parent=None, wide=True,
                clear_segments=C["clear_segments"]) | values


def random_farm(rng, family, split):
    f = C["families"][family]
    pos = random_grid(rng, *f["size"]) if "size" in f else row(rng, f["turbines"], f["along"], f["across"])
    u, angle = rng.random(), 5.0 * int(rng.integers(0, 72))
    kind = next(k for k, limit in C["designs"].items() if u < limit)
    w = weather(rng)
    seed, *wave_seeds, design_seed = seeds(rng, 4)
    return case((pos - pos.mean(0)) * D, seed, wave_seeds, split=split, family=family, wide=kind != "base", **w,
                mooring=dict(kind=kind, angle=angle, seed=design_seed, n=len(pos)))


def reference(c, parent):
    """The turbine farthest downstream alone in the wind field of the farm."""
    k = max(range(len(c["positions"])), key=lambda i: c["positions"][i][0])
    return c | dict(split="ref_" + c["split"], positions=[c["positions"][k]], azimuth=[c["azimuth"][k]], parent=parent,
                    mooring=c["mooring"] | dict(pick=k))


def plan():
    """The campaign: splits train and val with their references are open, test, replicates and test_n were held out."""
    rng, farms, first = np.random.default_rng(C["seed"]), [], C["first_id"]
    for family, f in C["families"].items():
        if n := f.get("farms"):
            held = round(n * C["held_out"])
            splits = ["val"] * held + ["test"] * held + ["train"] * (n - 2 * held)
            farms += [random_farm(rng, family, splits[i]) for i in rng.permutation(n)]
    farms = [farms[i] for i in rng.permutation(len(farms))]
    farms += [reference(c, first + i) for i, c in enumerate(farms) if "turbines" in C["families"][c["family"]]]
    for sx, sy, angle, ws, ti, design_seed in C["replicates"]["farms"]:
        for _ in range(C["replicates"]["n"]):
            seed, *wave_seeds = seeds(rng, 3)
            farms.append(case(rotated(grid(3, 3, sx * D, sy * D), angle), seed, wave_seeds, split="replicates", family="grid3x3",
                              ws=ws, wd=0.0, ti=ti, **waves(ws, 0.5), mooring=dict(kind="free", angle=0.0, seed=design_seed, n=9)))
    rng = np.random.default_rng(C["seed"] + 5)
    farms += [random_farm(rng, "grid4x4", "test_n") for _ in range(C["large_farms"])]
    return [dict(id=i) | c for i, c in enumerate(farms, first)]


def site_runs(name, pos, design, replicates):
    """Runs of a farm design in the frequent winds of the site; all designs get the same wind and wave seeds."""
    rng, out = np.random.default_rng(V["seed"]), []
    mooring = [[((90.0 - h) % 360.0, r, d, slack_factor(r, length)) for h, d, r, length in t] for t in np.asarray(design).tolist()]
    for ws in V["wind_speeds"]:
        for wd in V["directions"]:
            for i in range(3):
                seed, *wave_seeds = seeds(rng, 3)
                if i < replicates:
                    hs, tp = median_sea(ws)
                    ti = CFG["site"]["turbulence"][CFG["site"]["wind_speeds"].index(ws)]
                    out.append(case(pos, seed, wave_seeds, id=f"{name}_{ws:g}_{wd:g}_{i}", split="site", family=name, ws=ws,
                                    wd=float(wd), ti=ti, hs=hs, tp=tp, mooring=mooring, clear_segments=True))
    return out


def corner_design(rng):
    """Anchors on the smallest or largest radius and one gap between the lines at its upper limit."""
    r = SINGLE["relocation"]
    second = rng.choice(range(r["min_gap"], r["max_gap"] + 1, 5))
    h = round(rng.uniform(0, 360) / 5) * 5 % 360
    headings = [float(h), (h + r["max_gap"]) % 360.0, (h + r["max_gap"] + second) % 360.0]
    rng.shuffle(headings)
    return [(x, float(rng.choice(r["radius"])), round(rng.uniform(*r["diameter"]), 4), round(rng.uniform(*r["slack"]), 3))
            for x in headings]


def holds(design):
    """True if MoorPy finds the static equilibrium for 5 wind speeds and 8 directions."""
    with moordyn_file(lines(design)) as path:
        return all(np.isfinite(static_state(path, ws, wd)).all()
                   for ws in SINGLE["extended"]["wind_speeds"] for wd in SINGLE["sector_directions"])


def draw_moorings(kind, angle, seed, n, pick=None):
    """n designs of three lines (heading [deg], anchor radius [m], chain diameter [m], slack factor), or number `pick` of them."""
    base = [((h + angle) % 360.0, BASE["radius"], C["base_diameter"], round(slack_factor(BASE["radius"], BASE["length"]), 4))
            for h in BASE["headings"]]
    if kind == "base":
        out = [base] * n
    else:
        rng, out = random.Random(seed), []
        while len(out) < n:
            design = corner_design(rng) if rng.random() < C["corner_share"] else draw_design(rng, SINGLE["relocation"])
            if holds(design):
                out.append(design)
        if kind == "mixed":
            rng = random.Random(seed ^ 0xBA515)
            out = [base if rng.random() < C["base_share"] else design for design in out]
    return out if pick is None else [out[pick]]


def moorings(c):
    return draw_moorings(**c["mooring"]) if isinstance(c["mooring"], dict) else c["mooring"]


def folds(cases):
    """Fold of every farm: wind fields sorted by family and wind speed, dealt out in blocks of five."""
    def field(c):
        return C["folds"]["order"].index(c["family"]), c["ws"], c["id"] if c["parent"] is None else c["parent"]
    fields, rng, n = sorted({field(c) for c in cases}), np.random.default_rng(C["folds"]["seed"]), C["folds"]["n"]
    fold = {f: int(k) for i in range(0, len(fields), n) for f, k in zip(fields[i:i + n], rng.permutation(n))}
    return np.array([fold[field(c)] for c in cases])
