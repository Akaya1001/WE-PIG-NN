"""Evaluation of the site runs: damage and yield of the designs, and paired comparison in the same wind fields."""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import CFG
from .design import damage, states
from .targets import read_run

V = CFG["verification"]


def evaluate(folder):
    """Farm power [kW], line loads [kN] and extreme values of one run."""
    if (r := read_run(folder)) is None:
        return None
    lines = np.array(r["mooring"])[..., [0, 2, 1, 3]]                # heading, chain diameter, radius, slack factor
    return dict(design=r["family"], cell=(r["ws"], r["wd"]), seed=r["seed"], lines=lines, load=np.maximum(r["y"][:, 6:9].astype(float), 1e-3),
                power=np.clip(r["y"][:, 0].astype(float), 0.0, 15000.0).sum(), **{k: r["peak"][k].max() for k in ("utilization", "offset", "pitch")})


def table(folders, workers=8):
    """Runs by design, cell (wind speed, direction) and seed of the wind field."""
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for r in filter(None, pool.map(evaluate, folders)):
            out.setdefault(r["design"], {}).setdefault(r["cell"], {})[r["seed"]] = r
    return out


def weights(cells):
    g, wd, w = states()
    share = {(round(float(ws), 2), d): p for ws, d, p in zip(g[:, 0], wd, w)}
    w = np.array([share[c] for c in cells])
    return w / w.sum()


def summary(runs):
    """Damage and yield of a design in the simulated part of the wind rose, and its largest extreme values."""
    cells, every = sorted(runs), [r for c in runs.values() for r in c.values()]
    load = np.array([np.mean([r["load"] for r in runs[c].values()], 0) for c in cells])
    d = damage(load, every[0]["lines"], weights(cells))
    turbine, line = np.unravel_index(d.argmax(), d.shape)
    power = [np.mean([r["power"] for r in runs[c].values()]) for c in cells]
    return dict(runs=len(every), aep=8.76e-3 * float(weights(cells) @ power), damage=float(d.max()), line=f"T{turbine + 1}.L{line + 1}",
                safe=bool(d.max() <= 1.0 / V["safety"])) | {k: float(max(r[k] for r in every)) for k in ("utilization", "offset", "pitch")}


def compare(a, b, seed):
    """Damage ratio and yield gain [%] of design a over b with 95 % intervals and p-values.

    Only wind fields that both designs met count; each draw resamples the seeds within the cells and keeps the pairs."""
    cells = [(c, s) for c in sorted(a.keys() & b.keys()) if (s := sorted(a[c].keys() & b[c].keys()))]
    n, w = np.array([len(s) for _, s in cells]), weights([c for c, _ in cells])
    pick = np.floor(np.random.default_rng(seed).random((V["draws"], len(cells), n.max())) * n[:, None]).astype(int)
    result = []
    for runs in (a, b):
        lines = next(iter(runs[cells[0][0]].values()))["lines"]
        unit = damage(np.ones((1, *lines.shape[:2])), lines, np.ones(1)).ravel()
        worst, energy = np.zeros((V["draws"] + 1, unit.size)), np.zeros(V["draws"] + 1)            # row 0: the runs as they are
        for k, (c, s) in enumerate(cells):
            v = np.array([[runs[c][i]["power"], *runs[c][i]["load"].ravel()] for i in s])
            wide = v.mean(0) + math.sqrt(n[k] / max(n[k] - 1, 1)) * (v - v.mean(0))                # unbiased spread of small samples
            v = np.vstack([v.mean(0), np.maximum(wide, 1e-3)[pick[:, k, :n[k]]].mean(1)])
            energy += w[k] * v[:, 0]
            worst += w[k] * unit * v[:, 1:] ** 3
        result.append((worst.max(1), energy))
    ratio, gain = result[0][0] / result[1][0], 100.0 * (result[0][1] / result[1][1] - 1.0)

    def interval(v):
        return [float(q) for q in np.quantile(v[1:], [0.025, 0.975])]

    def p(cases):
        return (1 + int(cases[1:].sum())) / (V["draws"] + 1)
    return dict(pairs=int(n.sum()), ratio=float(ratio[0]), ratio_interval=interval(ratio), p_lower=p(ratio >= 1.0), gain=float(gain[0]),
                gain_interval=interval(gain), p_equivalent=max(p(gain <= -V["yield_margin"]), p(gain >= V["yield_margin"])))


def report(folders, workers=8):
    """Summary of all designs and all planned contrasts for which runs exist."""
    runs = table(folders, workers)
    return {k: summary(v) for k, v in runs.items()}, {(a, b): compare(runs[a], runs[b], s) for a, b, s in V["contrasts"] if a in runs and b in runs}
