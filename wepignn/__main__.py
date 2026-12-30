"""Command line: python -m wepignn {plan, simulate, features, train, predict, design, rotate, search, verify}."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml


def plan(a):
    from . import CFG, campaign, design, fastfarm
    if a.site:
        designs = design.catalogue()
        cases = [c for name, n in CFG["verification"]["replicates"].items() for c in campaign.site_runs(name, *designs[name], n)]
    else:
        cases = campaign.plan()
    cases = [c for c in cases if not a.only or str(c["id"]) in a.only]
    for c in cases:
        fastfarm.write(c, a.folder / str(c["id"]))
    print(f"{len(cases)} runs with {sum(len(c['positions']) for c in cases)} turbines in {a.folder}")


def simulate(a):
    from .fastfarm import simulate as run
    for folder in a.runs:
        run(folder, a.turbsim, a.fastfarm)


def finished(folder):
    return sorted(p.parent for p in folder.glob("*/run.json") if len(list(p.parent.glob("FF.T*.outb"))) == len(json.loads(p.read_text())["positions"]))


def features(a):
    from .targets import collect
    collect(finished(a.runs), a.tables, a.raft, a.workers)


def train(a):
    from .train import run
    run(a.tables, a.models, a.variant, a.device)


def catalogue(a):
    from .design import catalogue as read
    return read(a.file) if a.file else read()


def predict(a):
    from wemlp import TARGETS, turbine
    from . import graph, model, model_file
    from .design import wind_frame
    pos, x = wind_frame(*catalogue(a)[a.name], a.wd)
    f = graph.features(pos, np.array(turbine.features(a.ws, 0.0, a.ti, a.hs, a.tp)), x, graph.raft_model(a.raft))
    print("turbine", *(f"{t:>12s}" for t in TARGETS))
    for i, y in enumerate(model.Network(model_file(a.models, "mlp"))(f), 1):
        print(f"{i:7d}", *(f"{v:12.2f}" for v in y))


def design(a):
    from . import design as d
    designs = catalogue(a)
    names = list(dict.fromkeys([next(iter(designs)), *(a.names or designs)]))      # the first design is the base for LCOE and NPV
    base = None
    print(f"{'design':24s}{'AEP':>8s}{'D':>7s}{'D95':>7s}{'chain':>8s}{'LCOE':>7s}{'NPV':>7s}{'cross':>6s}{'a-a':>7s}{'l-a':>7s}\n"
          f"{'':24s}{'GWh':>8s}{'':7s}{'':7s}{'t':>8s}{'EUR':>7s}{'MEUR':>7s}{'':6s}{'m':>7s}{'m':>7s}")
    for name, r in zip(names, d.Pool(a.models, a.raft, a.workers)([designs[n] for n in names])):
        base = base or r
        cost, value = d.economics(r, base)
        crossings, anchors, line = d.clearance(*designs[name])
        extra = "".join(f"  {k} {r[k]:.3g}" for k in ("strength", "offset", "distance") if k in r)
        print(f"{name:24s}{r['aep']:8.2f}{r['d']:7.3f}{r['d95']:7.3f}{r['mass']:8.0f}{cost:7.2f}{value:7.1f}{crossings:6d}{anchors:7.1f}{line:7.1f}{extra}")


def rotate(a):
    from . import design as d
    pos, lines = catalogue(a)[a.name]
    chosen, buildable = d.choose_rotation(pos, lines, a.target)
    print(f"rotations that keep the clearances: {buildable} deg, closest to {a.target} deg: {chosen} deg")
    turned = {r: (pos, d.turned(lines, r)) for r in (0, a.target, chosen)}
    for (angle, design), r in zip(turned.items(), d.Pool(a.models, a.raft, a.workers)(list(turned.values()))):
        crossings, anchors, line = d.clearance(*design)
        print(f"{angle:3d} deg  yield {r['aep']:.2f} GWh  damage {r['d']:.3f}  crossings {crossings}  anchors {anchors:.1f} m  "
              f"line to anchor {line:.1f} m")


def search(a):
    from . import design as d
    assess = d.Pool(a.models, a.raft, a.workers)
    if a.kind == "layout":
        start = d.catalogue()["grid"][1]
        found = {k: (r["pos"], d.turned(start, r["rotation"])) for k, r in d.reoptimize(assess).items()}
    else:
        found = {k: (r["pos"], r["lines"]) for k, r in d.codesign(assess).items()}
    a.out.write_text(yaml.safe_dump({k: dict(positions=p.tolist(), lines=q.tolist()) for k, (p, q) in found.items()}, default_flow_style=None))


def verify(a):
    from .verify import report
    summaries, contrasts = report(finished(a.runs), a.workers)
    for name, r in summaries.items():
        print(f"{name:24s}{r['runs']:3d} runs  damage {r['damage']:.3f} ({r['line']}, factor {1 / r['damage']:.2f})  offset {r['offset']:.1f} m  "
              f"utilization {r['utilization']:.3f}  pitch {r['pitch']:.1f} deg")
    for (first, second), r in contrasts.items():
        (low, high), (less, more) = r["ratio_interval"], r["gain_interval"]
        print(f"{first} / {second}: {r['pairs']} pairs, damage ratio {r['ratio']:.3f} [{low:.3f}; {high:.3f}] p {r['p_lower']:.4f}, "
              f"yield {r['gain']:+.2f} % [{less:+.2f}; {more:+.2f}] p of equivalence {r['p_equivalent']:.4f}")


def main():
    p = argparse.ArgumentParser(prog="wepignn", description=__doc__)
    sub = p.add_subparsers(required=True)

    def command(run, text, *folders):
        q = sub.add_parser(run.__name__, help=text)
        q.set_defaults(run=run)
        for f in folders:
            q.add_argument(f, type=Path)
        if run in (features, predict, design, rotate, search):
            q.add_argument("--raft", action="store_true", help="frequency-domain model instead of the fast estimate (needs WEMLP_MODEL)")
        if run in (features, design, rotate, search, verify):
            q.add_argument("--workers", type=int, default=8)
        if run in (predict, design, rotate):
            q.add_argument("--file", type=Path, help="own designs in the format of designs.yml")
        return q
    q = command(plan, "input files of the campaign, one folder per run", "folder")
    q.add_argument("--site", action="store_true", help="runs of the final designs instead of the training campaign")
    q.add_argument("--only", nargs="*", help="numbers of the runs")
    q = command(simulate, "TurbSim and FAST.Farm for the given run folders")
    q.add_argument("runs", type=Path, nargs="+")
    q.add_argument("--turbsim", default="turbsim")
    q.add_argument("--fastfarm", default="FAST.Farm")
    command(features, "features and corrected loads of all finished runs", "runs", "tables")
    q = command(train, "cross-validation and training of all models", "tables", "models")
    q.add_argument("--variant", choices=["registered", "tuned"], default="registered", help="settings of the published or of the tuned model")
    q.add_argument("--device", default="cpu")
    q = command(predict, "power, loads and offsets of every turbine of a design in one wind and sea state (node MLP)", "models")
    q.add_argument("name")
    for name, default in (("ws", 11.0), ("wd", 0.0), ("ti", 12.69), ("hs", None), ("tp", None)):
        q.add_argument(f"--{name}", type=float, default=default)
    q = command(design, "yield, damage, cost and clearances of designs", "models")
    q.add_argument("--names", nargs="*", help="only these designs and the first one of the file, the base for LCOE and NPV")
    q = command(rotate, "common rotation of all moorings that keeps the clearances", "models")
    q.add_argument("name")
    q.add_argument("--target", type=int, default=46, help="wanted rotation [deg], default: rotation of the co-design")
    q = command(search, "optimize layout and rotation, or layout and mooring", "models")
    q.add_argument("kind", choices=["layout", "codesign"])
    q.add_argument("out", type=Path)
    command(verify, "damage and yield of the simulated designs", "runs")
    a = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)                     # show the progress in log files at once
    a.run(a)


if __name__ == "__main__":
    main()
