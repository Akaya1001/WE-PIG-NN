"""Training of all farm models: five-fold cross-validation, the final models and the errors on the held-out farms."""
from pathlib import Path

import joblib
import numpy as np
import torch

from . import CFG, boosting, campaign, conformal, graph, metrics, model
from .extremes import Extremes, errors
from .targets import load


def cross(fold, fit, predict):
    """Predictions (n, 12) by models that have not seen the fold; the model of fold -1, the held-out farms, knows all other farms."""
    out, fitted = np.zeros((len(fold), 12)), {}
    for k in (*range(fold.max() + 1), -1):
        fitted[k] = fit((fold >= 0) & (fold != k), k)
        if (fold == k).any():
            out[fold == k] = predict(fitted[k], fold == k)
    return out, fitted


def networks(f, y, fold, message_passing, rate, device="cpu", epochs=CFG["network"]["epochs"]):
    data = graph.tensors(f, message_passing)

    def part(m):
        return model.select(data, data["farm"][torch.tensor(m)].unique())

    def fit(m, k):
        return model.Network(model.train(part(m), y[m], message_passing, 9000 if k < 0 else 3000 * k, epochs=epochs, rate=rate, device=device))
    return cross(fold, fit, lambda net, m: net.run(part(m)))


def trees(f, y, fold, settings):
    return cross(fold, lambda m, k: boosting.fit(graph.take(f, m), y[m], settings), lambda bag, m: boosting.predict(bag, graph.take(f, m)))


def stack(members, y, diameter, slack, fold):
    return cross(fold, lambda m, k: boosting.Stacker().fit(members[m], y[m], diameter[m], slack[m]),
                 lambda s, m: s.predict(members[m], slack[m]))


def calibrate(members, pred, stackers, y, slack, fold, level):
    """Share of the values inside the intervals, share below the upper bounds, and the calibration for new farms."""
    inside, below = np.zeros_like(y, bool), np.zeros_like(y, bool)
    for k, s in stackers.items():
        m, new = (fold >= 0) & (fold != k), fold == k
        c = conformal.fit(y[m], pred[m] if k < 0 else s.predict(members[m], slack[m]), members[m], slack[m], level)
        if new.any():
            low, high, upper = conformal.interval(c, pred[new], members[new], slack[new])
            inside[new], below[new] = (y[new] >= low) & (y[new] <= high), y[new] <= upper
    return inside, below, c


def run(folder, models, variant="registered", device="cpu"):
    """Train on the tables of `targets.collect`, print all errors and save the models."""
    f, y, runs = load(Path(folder) / "farms.npz")
    y, split = y.astype(float), np.array([r["split"].removeprefix("ref_") for r in runs])
    known, fold = np.isin(split, ("train", "val")), np.full(len(runs), -1)
    fold[known] = campaign.folds([r for r, k in zip(runs, known) if k])
    field = np.array([r["id"] if r["parent"] is None else r["parent"] for r in runs])
    fold, split, field = (v[f["farm"]] for v in (fold, np.where(known, "open", split), field))
    seen, slack, rate, p = fold >= 0, graph.is_slack(f), CFG["network"]["learning_rate"], {}

    def show(name, q):
        p[name] = q
        for s in ("open", *np.unique(split[~seen])):
            print(f"{s:12s}{name:14s}" + "  ".join(f"{k} {v:.3f}" for k, v in metrics.scores(y[split == s], q[split == s], f["x"][split == s]).items()), flush=True)
    q, mlp = networks(f, y, fold, False, rate["mlp"], device)
    show("node MLP", q)
    q, gnn = networks(f, y, fold, True, rate[variant], device)
    show("graph network", q)
    q, bags = trees(f, y, fold, variant)
    show("boosting", q)
    members = np.stack([p["graph network"], p["boosting"]], -1)
    q, stackers = stack(members, y, f["x"][:, [1, 5, 9]], slack, fold)
    show("verification", q)
    for k, v in metrics.compare(y[seen], p["graph network"][seen], p["node MLP"][seen], f["x"][seen], field[seen], CFG["bootstrap"]["margin"]).items():
        print(f"graph network - node MLP  {k:10s}{v}")

    intervals = {}
    for level in (0.90, 0.95):
        inside, below, intervals[level] = calibrate(members, q, stackers, y, slack, fold, level)
        for s in ("open", *np.unique(split[~seen])):
            print(f"{s:12s}line loads inside the {level:.0%} interval: {inside[split == s, 6:9].mean():.1%}, below its upper bound: {below[split == s, 6:9].mean():.1%}")

    models, names = Path(models), CFG["files"]
    models.mkdir(parents=True, exist_ok=True)
    torch.save(mlp[-1].export, models / names["mlp"])
    torch.save(gnn[-1].export, models / names["gnn"])
    joblib.dump(dict(hgbr_models=bags[-1], stacker=stackers[-1], intervals=intervals, conformal=conformal.factors(y[seen], q[seen], f["x"][seen], f["farm"][seen])),
                models / names["boosting"], compress=3)
    extremes(Path(folder) / "fast.npz", fold, split).save(models)


def extremes(table, fold, split):
    f, e = load(table)[0], Extremes()
    report = {"open": e.fit(graph.take(f, fold >= 0), {k: v[fold >= 0] for k, v in f["peak"].items()}, fold[fold >= 0])}
    for s in np.unique(split[fold < 0]):
        p = e.predict(graph.take(f, split == s))
        report[s] = {k: errors(v[split == s], p[k][0]) | dict(coverage=100.0 * float((v[split == s] <= p[k][1]).mean())) for k, v in f["peak"].items()}
    for s, r in report.items():
        for name, v in r.items():
            print(f"{s:12s}{name:16s}" + "  ".join(f"{k} {q:.2f}" for k, q in v.items()))
    return e
