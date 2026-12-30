"""Results of the farm runs: 12 targets per turbine, replay of nearly slack lines and the training table."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from wemlp.dataset import L, damage_equivalent_load, read_outb, targets
from wemlp.mooring import M, MD, moordyn_text, segments
from wemlp.turbine import features as global_features

from . import graph
from .extremes import breaking_load

MOTION = ("PtfmSurge", "PtfmSway", "PtfmHeave", "PtfmRoll", "PtfmPitch", "PtfmYaw")


def replay(path, rows, line):
    """Damage-equivalent load [kN] of one line that MoorDyn calculates again from the platform motion of the finished run.

    The number of segments keeps the touchdown point off the nodes. Needs the package moordyn_fix of the repository MoorDyn-Fix
    with its library for MoorDyn from OpenFAST v3.5.3."""
    from moordyn_fix.moordyn_f import MoorDynFastRunner
    from moordyn_fix.paths import LIB_MDF_353
    ch, dt = read_outb(path, 0.0)
    move = np.stack([ch[k] if i < 3 else np.radians(ch[k]) for i, k in enumerate(MOTION)], 1)
    late = np.arange(len(move)) * dt >= L["start"]
    row, (roll, pitch) = rows[line], move[late, 3:5].T
    x, y = map(float, row["fairlead"])
    height = move[late, 2] - x * np.sin(pitch) + y * np.sin(roll) - M["fairlead_depth"]
    n = segments([row], move[late, :2].mean(0), [M["water_depth"] + height.mean()])
    if n == [M["segments"]]:
        return None
    speed = np.gradient(move, dt, axis=0)
    out = MoorDynFastRunner(LIB_MDF_353).run(
        moordyn_text([row], n).splitlines(), np.float32(move), dt, np.float32(speed), np.float32(np.gradient(speed, dt, axis=0)),
        MD["g"], MD["rho"], M["water_depth"], n_ramp=200, n_hold=200, max_chans=8)["outputs"][:, 0]
    return damage_equivalent_load(out[late].astype(float) * 1e-3, dt, 3)


def read_run(folder):
    """A finished run with features x and g, targets y and extreme values; None if it is too short or a rotor turned backwards."""
    folder = Path(folder)
    c = json.loads((folder / "run.json").read_text())
    x, y, peak = np.array(c["x"]), [], []
    for i, rest in enumerate(x[:, 15:17], 1):
        ch, dt = read_outb(folder / f"FF.T{i}.outb")
        y.append(targets(ch, dt))
        if y[-1] is None:
            return None
        move, tension = np.stack([ch["PtfmSurge"], ch["PtfmSway"]]), np.stack([ch[f"FAIRTEN{k}"] for k in (1, 2, 3)]) * 1e-3
        y[-1] = y[-1].astype(float) + np.r_[np.zeros(9), rest, 0.0]                 # FAST.Farm counts from the static position
        peak.append(dict(tension=tension.max(1), tension_999=np.quantile(tension, 0.999, 1), pitch=np.abs(ch["PtfmPitch"]).max(),
                         offset=np.hypot(*(move + rest[:, None])).max(), dynamic_offset=np.hypot(*(move - move.mean(1, keepdims=True))).max()))
    peak = {k: np.array([p[k] for p in peak]) for k in peak[0]}
    peak["utilization"] = (peak["tension"] / breaking_load(x)).max(1)
    g = global_features(c["ws"], 0.0, c["ti"], c["hs"], c["tp"], 0.0)
    return c | dict(folder=folder, peak=peak, **{k: np.float32(v) for k, v in dict(pos=c["pos"], x=x, g=g, y=y).items()})


def _features(job):
    r, raft = job
    torch.set_num_threads(1)
    return graph.features(r["pos"], r["g"], r["x"], graph.raft_model(raft))


def collect(folders, out, raft=False, workers=8):
    """Read all finished runs, calculate their features and replace the loads of nearly slack lines; writes the training tables.

    farms.npz holds the features with RAFT if wanted, fast.npz always those without, for the models of the extreme values."""
    with ProcessPoolExecutor(workers) as pool:
        runs = [r for r in pool.map(read_run, folders) if r]
        fast = graph.join(list(pool.map(_features, [(r, False) for r in runs])))
        f = graph.join(list(pool.map(_features, [(r, True) for r in runs]))) if raft else fast
    y = np.concatenate([r["y"] for r in runs])
    owner = [(r, i) for r in runs for i in range(len(r["pos"]))]
    todo = [(k, line, *owner[k]) for k, line in np.argwhere(graph.is_slack(f)).tolist() if not owner[k][0]["clear_segments"]]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:                 # MoorDyn keeps global state
        jobs = [pool.submit(replay, r["folder"] / f"FF.T{i + 1}.outb", r["lines"][i], line) for _, line, r, i in todo]
        for (k, line, *_), job in zip(todo, jobs):
            if (load := job.result()) is not None:
                y[k, 6 + line] = load
    fast["peak"] = {k: np.concatenate([r["peak"][k] for r in runs]) for k in runs[0]["peak"]}
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, features in dict(farms=f, fast=fast).items():
        save(Path(out) / f"{name}.npz", features, y, [{k: r[k] for k in ("id", "parent", "split", "family", "ws")} for r in runs])


def save(path, f, y, runs):
    flat = {f"{k}/{q}" if isinstance(v, dict) else k: w for k, v in f.items() for q, w in (v.items() if isinstance(v, dict) else [(0, v)])}
    np.savez_compressed(path, y=y, runs=json.dumps(runs), **flat)


def load(path):
    """Features, targets and run data of a table written by `collect`."""
    z, f = np.load(path), {}
    for k in z.files:
        group, _, name = k.partition("/")
        if name:
            f.setdefault(group, {})[name] = z[k]
        elif k not in ("y", "runs"):
            f[k] = z[k]
    return f, z["y"], json.loads(str(z["runs"]))
