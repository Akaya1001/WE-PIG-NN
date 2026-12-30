"""Assessment of farm designs (yield, fatigue damage, limits, clearances) and search for better ones."""
import atexit
import math
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml
from wemlp import turbine
from wemlp.mooring import M, line_length

from . import CFG, graph
from .boosting import Verification
from .extremes import Extremes, breaking_load
from .metrics import log_damage

SITE, FATIGUE, LIMIT, SEARCH, D = CFG["site"], CFG["fatigue"], CFG["limits"], CFG["search"], CFG["farm"]["rotor_diameter"]


def catalogue(path=Path(__file__).parent / "designs.yml"):
    """Designs by name: positions (n, 2) [m] and lines (n, 3, 4) with heading [deg, compass], chain diameter, anchor radius, length [m].

    The lines in the file are the same for all turbines, shape (3, 4), or given for each one."""
    out = {}
    for name, d in yaml.safe_load(Path(path).read_text()).items():
        pos = np.array(d["positions"], float)
        lines = np.broadcast_to(np.array(d["lines"], float), (len(pos), 3, 4)).copy()
        lines[..., 1] = np.minimum(lines[..., 1] * np.reshape(d.get("scale", 1.0), (-1, 1)), SEARCH["diameter"][1]) * d.get("strengthen", 1.0)
        out[name] = pos, turned(lines, d.get("rotation", 0.0))
    return out


def turned(lines, angle):
    """Lines with all headings of a turbine rotated by `angle` [deg], one value or one per turbine."""
    lines = np.array(lines, float)
    lines[..., 0] = (lines[..., 0] + np.reshape(angle, (-1, 1))) % 360.0
    return lines


def states():
    """Global features (n, 12), wind direction [deg] and probability of the sea states at the site."""
    ws = np.array(SITE["wind_speeds"])
    edges = np.r_[SITE["wind_range"][0], (ws[:-1] + ws[1:]) / 2.0, SITE["wind_range"][1]]
    share = np.diff(-np.exp(-math.pi / 4.0 * (edges / SITE["mean_wind_speed"]) ** 2))
    g = np.array([turbine.features(u, 0.0, ti) for u, ti in zip(ws, SITE["turbulence"])])
    g[:, 5] = np.maximum(g[:, 5], math.exp(-40.0))                  # limit used in the thesis; the trees notice such small numbers
    wd = np.array(SITE["directions"], float)
    return np.repeat(g, len(wd), 0), np.tile(wd, len(ws)), np.outer(share / share.sum(), SITE["direction_weights"]).ravel()


def wind_frame(pos, lines, wd):
    """Positions and the 12 mooring features per turbine for wind along +x."""
    c, s = math.cos(math.radians(wd)), math.sin(math.radians(wd))
    x = np.stack([(lines[..., 0] - wd) % 360.0, M["diameter_factor"] * lines[..., 1], lines[..., 2] / M["water_depth"],
                  lines[..., 3] / M["water_depth"]], -1)
    return np.c_[c * pos[:, 0] - s * pos[:, 1], s * pos[:, 0] + c * pos[:, 1]], x.reshape(len(pos), 12)


def spacing(pos):
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return float(d[np.triu_indices(len(pos), 1)].min())


class Assessor:
    """Assesses designs with the models in `folder`; `raft` replaces the fast estimate of the dynamics by RAFT."""

    def __init__(self, folder, raft=False):
        self.model, self.extremes = Verification(folder), Extremes.load(folder)
        self.raft, self.states = graph.raft_model(raft), states()

    def __call__(self, design):
        (pos, lines), (g, wd, weight) = design, self.states
        kind = np.float32 if self.raft else np.float64                # as in the thesis; the trees react to the last digits
        inputs = [(*wind_frame(pos, lines, direction), inflow) for inflow, direction in zip(g, wd)]
        f = graph.join([graph.features(kind(p), kind(inflow), kind(x), self.raft) for p, x, inflow in inputs])
        y = self.model(f).reshape(len(wd), len(pos), 12)
        out = dict(aep=8.76e-3 * float(weight @ np.clip(y[..., 0], 0.0, 15000.0).sum(1)), spacing=spacing(pos),      # GWh, m
                   mass=float((M["mass_factor"] * lines[..., 1] ** 2 * lines[..., 3]).sum() / 1e3),                   # t
                   damage=damage(y[..., 6:9], lines, weight), tension=float(f["static"]["wake_T_tot_mn"].min() * 1e3))  # kN
        out |= dict(d=float(out["damage"].max()), d95=float(out["damage"].max() * self.model.factors["life_conformal_mult"]))
        if self.extremes:
            e = self.extremes.predict(f, search=True)
            out |= dict(strength=max(e["utilization"][1].max(), (e["tension"][1] / breaking_load(f["x"])).max()),
                        offset=e["offset"][0].max(), distance=np.quantile(self.extremes.distance(f), 0.95) / self.extremes.typical)
        return out | dict(excess=excess(out), feasible=out["d95"] <= LIMIT["damage"] and excess(out) == 0 and out["spacing"] >= LIMIT["spacing"])


def damage(load, lines, weight):
    """Fatigue damage of each line over the design life; loads (states, n, 3) in kN."""
    cycles = FATIGUE["life"] * 365.25 * 86400.0                      # loads are given for a reference frequency of 1 Hz
    return cycles / FATIGUE["sn_parameter"] * np.tensordot(weight, 10.0 ** log_damage(load, M["diameter_factor"] * lines[..., 1]), 1)


def excess(r):
    """Weighted violation of the limits on strength, offset, tension and distance to the training data."""
    p = SEARCH["penalties"]
    out = p["tension"] * max(0.0, LIMIT["tension"] - r["tension"])
    if "strength" in r:
        out += (p["strength"] * max(0.0, r["strength"] - 1.0 / LIMIT["strength"]) + p["offset"] * max(0.0, r["offset"] - LIMIT["offset"])
                + p["distance"] * max(0.0, r["distance"] - LIMIT["distance"]))
    return float(out)


def economics(r, base):
    """Levelized cost [EUR/MWh] and net present value relative to a base design [million EUR]."""
    c = CFG["economics"]
    annuity = c["interest"] / (1.0 - (1.0 + c["interest"]) ** -c["life"])
    chain = (r["mass"] - base["mass"]) * c["chain"] / 1e6
    return ((c["investment"] + chain) * annuity + c["operation"]) * 1e3 / r["aep"], (r["aep"] - base["aep"]) * c["energy"] / 1e3 / annuity - chain


# Clearances between the moorings of different turbines, seen from above

def clearance(pos, lines, offset=0.0):
    """Number of crossings, smallest distance between anchors and between lines and foreign anchors [m].

    offset: mean platform displacement (n, 2) that moves the fairleads but not the anchors."""
    n, h = len(pos), np.radians(lines[..., 0])
    u = np.stack([np.sin(h), np.cos(h)], -1)                        # compass: 0 = +y, clockwise
    a = (pos[:, None] + lines[..., 2:3] * u).reshape(-1, 2)
    f = ((pos + offset)[:, None] + M["fairlead_radius"] * u).reshape(-1, 2)
    owner, d, gap = np.repeat(np.arange(n), 3), a - f, f[None] - f[:, None]
    other = owner[:, None] != owner[None]

    def cross(p, q):
        return p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    det = cross(d[:, None], d[None])
    det = np.where(np.abs(det) > 1e-12, det, np.nan)
    s, t = cross(gap, d[None]) / det, cross(gap, d[:, None]) / det
    crossing = other & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    to = a[None] - f[:, None]                                       # from the fairlead of line i to anchor j
    along = np.clip((to * d[:, None]).sum(-1) / (d ** 2).sum(-1)[:, None], 0.0, 1.0)
    apart = [np.linalg.norm(v, axis=-1)[other].min() for v in (a[:, None] - a[None], to - along[..., None] * d[:, None])]
    return int(crossing.sum() // 2), *map(float, apart)


def geometry(pos, lines):
    """Violation of the clearances and the least favourable values if all headings are off by the installation tolerance."""
    rows = np.array([clearance(pos, turned(lines, q)) for q in (-LIMIT["tolerance"], 0.0, LIMIT["tolerance"])])
    worst = int(rows[:, 0].max()), rows[:, 1].min(), rows[:, 2].min()
    violation = 10.0 * worst[0] + sum(max(0.0, limit - v) for limit, v in (
        (LIMIT["anchor_anchor"], worst[1]), (LIMIT["line_anchor"], worst[2]), (LIMIT["spacing"], spacing(pos)))) / 10.0
    return (0.0 if violation <= 1e-9 else violation), worst


def choose_rotation(pos, lines, target):
    """Whole-degree rotation of all moorings that is closest to `target` and buildable, and all buildable rotations [deg]."""
    period = 120
    ok = {r: worst for r in range(period) for violation, worst in [geometry(pos, turned(lines, r))] if violation == 0}
    return min(ok, key=lambda r: (min((r - target) % period, (target - r) % period), -ok[r][2])), list(ok)


# Search

def repair(pos, half):
    """Push turbines apart until they keep the smallest spacing inside the square of half width `half`."""
    p, limit = np.clip(np.array(pos, float).reshape(-1, 2), -half, half), LIMIT["spacing"]
    for margin in (2.0, 0.5):
        for _ in range(80):
            moved = False
            for i in range(len(p)):
                for j in range(i + 1, len(p)):
                    v = p[j] - p[i]
                    dist = math.hypot(*v)
                    if dist < limit + margin:
                        moved, angle = True, 0.73 * (i + 1) + 1.17 * j
                        push = 0.55 * (limit + margin - dist) * (v / dist if dist > 1e-3 else np.array([math.cos(angle), math.sin(angle)]))
                        p[i] -= push
                        p[j] += push
            p = np.clip(p, -half, half)
            if spacing(p) >= limit and (margin < 1.0 or not moved):
                break
        if spacing(p) >= limit:
            break
    return p


def minimize(run, start, spread, low, high, population, generations, seed):
    """CMA-ES with diagonal covariance on variables scaled to [0, 1]; `run` maps a list of vectors to rows with a score."""
    rng, n, span = np.random.default_rng(seed), len(start), np.maximum(high - low, 1e-8)
    mean, scale, sigma = np.clip((start - low) / span, 0.0, 1.0), np.clip(spread / span, 0.01, 0.35), 1.0
    mu = max(2, population // 2)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    eff = 1.0 / (w ** 2).sum()
    cs, cc = (eff + 2.0) / (n + eff + 5.0), (4.0 + eff / n) / (n + 4.0 + 2.0 * eff / n)
    ds = 1.0 + 2.0 * max(0.0, math.sqrt((eff - 1.0) / (n + 1.0)) - 1.0) + cs
    c1 = 2.0 / ((n + 1.3) ** 2 + eff)
    cm = min(1.0 - c1, 2.0 * (eff - 2.0 + 1.0 / eff) / ((n + 2.0) ** 2 + eff))
    chi = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
    ps, pc, c = np.zeros(n), np.zeros(n), np.ones(n)
    history = run([np.clip(start, low, high)])
    for gen in range(1, generations + 1):
        y = np.array([np.clip(mean + sigma * scale * np.sqrt(c) * rng.standard_normal(n), 0.0, 1.0) for _ in range(population)])
        rows = run(list(low + y * span))
        history += rows
        best, old = y[np.argsort([r["score"] for r in rows])[:mu]], mean
        mean = w @ best
        step, dy = (mean - old) / np.maximum(sigma * scale, 1e-8), (best - old) / np.maximum(sigma * scale, 1e-8)
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * eff) * step / np.sqrt(np.maximum(c, 1e-8))
        size = np.linalg.norm(ps)
        steady = float(size / math.sqrt(max(1.0 - (1.0 - cs) ** (2 * gen), 1e-8)) < (1.4 + 2.0 / (n + 1.0)) * chi)
        pc = (1.0 - cc) * pc + steady * math.sqrt(cc * (2.0 - cc) * eff) * step
        c = np.clip((1.0 - c1 - cm) * c + c1 * (pc ** 2 + (1.0 - steady) * cc * (2.0 - cc) * c) + cm * (w[:, None] * dy ** 2).sum(0), 0.05, 10.0)
        sigma = float(np.clip(sigma * math.exp(cs / ds * (size / chi - 1.0)), 0.15, 2.5))
    return history


def mooring_pattern(z, n):
    """Lines of all turbines from 11 + n variables: heading, two sector angles, three diameters, three radii, slack and its skew, scales."""
    low, high = SEARCH["diameter"]
    second = np.clip(z[2], SEARCH["sector"][0], min(SEARCH["sector"][1], 290.0 - z[1]))
    beta = np.clip([z[9] + z[10], z[9] + z[10], z[9] - z[10]], 0.185, 0.260)
    lines = np.zeros((n, 3, 4))
    lines[..., 0] = np.array([z[0], z[0] + z[1], z[0] + z[1] + second]) % 360.0
    lines[..., 1] = np.clip(z[3:6] * z[11:, None], low, high)
    lines[..., 2], lines[..., 3] = z[6:9], [line_length(r, b) for r, b in zip(z[6:9], beta)]
    return lines


class Pool:
    """Assesses lists of designs in parallel processes."""

    def __init__(self, folder, raft=False, workers=8):
        self.pool = get_context("spawn").Pool(workers, _start, (folder, raft))
        atexit.register(self.close)

    def close(self):
        """Let the processes finish."""
        self.pool.close()
        self.pool.join()

    def __call__(self, designs):
        return self.pool.map(_assess, designs, chunksize=1)


def _start(folder, raft):
    import torch
    torch.set_num_threads(1)
    _start.assessor = Assessor(folder, raft)


def _assess(design):
    return _start.assessor(design)


def reoptimize(assess, log=print):
    """Optimize the positions for yield and then the mooring rotation, or both together; all lines equal (Table 42)."""
    c, half = SEARCH["reoptimization"], SEARCH["half_width"]["small"]
    grid, lines = catalogue()["grid"]
    n, zero, period = len(grid), np.zeros(len(grid)), 120.0

    def runner(decode, score, buildable=True):
        def run(vectors):
            rows = []
            for z in vectors:
                pos, angle = decode(z)
                rows.append(dict(pos=pos, rotation=angle % period, violation=geometry(pos, turned(lines, angle))[0]))
            todo = [r for r in rows if not (buildable and r["violation"])]
            for r, result in zip(todo, assess([(r["pos"], turned(lines, r["rotation"])) for r in todo])):
                r.update(result)
            for r in rows:
                r["score"] = score(r) if "aep" in r else 1e4 + r["violation"]
            return rows
        return run

    def by_yield(r):
        return -100.0 * r["aep"] / reference["aep"] + r["excess"]

    def by_damage(r, required=0.0):
        return math.log(r["d"]) + r["excess"] + 20.0 * max(0.0, (required - r["aep"]) / max(required, 1.0) * 100.0)

    def best(rows, required=0.0):
        return min((r for r in rows if r.get("excess") == 0 and r["aep"] >= required), key=lambda r: r["score"])

    def report(name, r):
        log(f"{name:28s} AEP {r['aep']:.2f} GWh  D {r['d']:.3f}  rotation {np.unique(r['rotation'].round(1)).tolist()}")
        return r
    reference = report("grid", runner(lambda z: (grid, z), lambda r: 0.0, False)([zero])[0])
    found, edge = [], np.full(2 * n, half)
    for i, seed in enumerate(c["layout"]["seeds"]):
        start = repair(np.random.default_rng(seed).uniform(-half, half, (n, 2)), half) if i else grid
        found.append(best(minimize(runner(lambda z: (repair(z, half), zero), by_yield, False), start.ravel(), np.full(2 * n, c["layout"]["spread"]),
                                   -edge, edge, c["layout"]["population"], c["layout"]["generations"], seed)))
    layout = report("layout", min(found, key=lambda r: r["score"]))
    same = report("one rotation", best(runner(lambda z: (layout["pos"], z), by_damage)([zero + r for r in range(int(period))])))
    s = c["rotation"]
    each = report("rotation per turbine", best(minimize(
        runner(lambda z: (layout["pos"], z), by_damage), same["rotation"], np.full(n, s["spread"]), same["rotation"] - 60.0, same["rotation"] + 60.0,
        s["population"], s["generations"], s["seeds"][0])))
    j, required, joint = c["joint"], (1.0 - c["yield_tolerance"]) * each["aep"], []
    for (pos, angle), seed in zip(((layout["pos"], each["rotation"]), (grid, zero)), j["seeds"]):
        rows = minimize(runner(lambda z: (repair(z[:2 * n], half), z[2 * n:]), lambda r: by_damage(r, required)), np.r_[pos.ravel(), angle],
                        np.r_[np.full(2 * n, j["spread"][0]), np.full(n, j["spread"][1])], np.r_[-edge, angle - 60.0], np.r_[edge, angle + 60.0],
                        j["population"], j["generations"], seed)
        joint.append(report("joint", best(rows, required)))
    return dict(reference=reference, layout=layout, same=same, each=each, joint=min(joint, key=lambda r: r["score"]))


def codesign(assess, log=print):
    """First search: positions for yield, then positions and moorings together for three prices of the chain, no clearances (Table 61)."""
    c, half, (grid, lines) = SEARCH["codesign"], SEARCH["half_width"]["large"], catalogue()["grid"]
    n, edge = len(grid), np.full(2 * len(grid), half)
    start, spread, low, high = np.array([*c["variables"].values(), *[c["scale"]] * n], float).T
    low, high, spread = np.r_[-edge, low], np.r_[edge, high], np.r_[np.full(2 * n, c["spread"]), spread]

    def best(name, decode, score, z, spread, low, high, seed):
        def run(vectors):
            designs = [decode(v) for v in vectors]
            rows = [dict(z=v, pos=p, lines=q) | r for v, (p, q), r in zip(vectors, designs, assess(designs))]
            for r in rows:
                r["score"] = score(r)
            return rows
        r = min(minimize(run, z, spread, low, high, c["population"], c["generations"], seed), key=lambda r: r["score"])
        log(f"{name:12s} AEP {r['aep']:.2f} GWh  D {r['d']:.3f}  D95 {r['d95']:.3f}  chain {r['mass']:.0f} t")
        return r
    grid_yield, s = assess([(grid, lines)])[0]["aep"], c["layout"]
    found = dict(layout=best("layout", lambda z: (repair(z, half), lines), lambda r: -r["aep"], repair(s["start"], half).ravel(),
                             np.full(2 * n, s["spread"]), -edge, edge, s["seed"]))
    z = np.r_[found["layout"]["pos"].ravel(), start]
    for name, (price, gain, seed) in c["runs"].items():
        def score(r):
            missing = c["damage"] * max(0.0, r["d95"] - LIMIT["damage"]) + 2.0 * max(0.0, gain - (r["aep"] - grid_yield)) * (gain > 0)
            return price * r["mass"] - r["aep"] + c["penalty"] * (r["excess"] + missing)
        found[name] = best(name, lambda z: (repair(z[:2 * n], half), mooring_pattern(z[2 * n:], n)), score, z, spread, low, high, seed)
        z = found[name]["z"]
    return found
