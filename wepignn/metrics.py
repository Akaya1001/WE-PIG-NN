"""Error measures of the farm surrogates and paired bootstrap over wind fields."""
import math

import numpy as np

from . import CFG


def log_damage(load, diameter):
    """log10 of the cubed stress range (MPa^3) of each line; loads in kN, MoorDyn diameters in m."""
    area = 0.5 * math.pi * (np.asarray(diameter) / 1.8) ** 2
    return 3.0 * np.log10(np.maximum(load, 1e-3) * 1e-3 / area)


def parts(y, p, x):
    """Contributions of each turbine to the error sums (n, columns)."""
    line, truth = p[:, 6:9], y[:, 6:9]
    critical = log_damage(line, x[:, [1, 5, 9]]).max(1) - log_damage(truth, x[:, [1, 5, 9]]).max(1)
    return np.c_[np.ones(len(y)), np.abs(y), (p - y) ** 2, critical ** 2, np.abs(line - truth).sum(1),
                 (np.abs(line - truth) / np.maximum(truth, 1e-3)).mean(1)]


def combine(s):
    """Error measures from sums over turbines (..., columns)."""
    n, size, square = s[..., :1], np.maximum(s[..., 1:13], 1e-12), s[..., 13:25]
    rmse = np.sqrt(square / n)
    nrmse = 100.0 * rmse / (size / n)
    return dict(E1=nrmse[..., 6:9].mean(-1), E2=np.sqrt(s[..., 25] / n[..., 0]), WAPE=100.0 * s[..., 26] / size[..., 6:9].sum(-1),
                MAPE=100.0 * s[..., 27] / n[..., 0], power=nrmse[..., 0], structure=nrmse[..., 1:6].mean(-1), surge=rmse[..., 9],
                sway=rmse[..., 10], yaw=rmse[..., 11])


def scores(y, p, x):
    """E1, WAPE, MAPE, power and structure in %, E2 in units of log10 damage, surge and sway in m, yaw in deg."""
    return {k: float(v) for k, v in combine(parts(y, p, x).sum(0)).items()}


def compare(y, a, b, x, field, margin=None):
    """Differences a - b with 95 % intervals from resampling whole wind fields; with `margin` also the TOST p-value per measure."""
    c, (_, unit) = CFG["bootstrap"], np.unique(field, return_inverse=True)
    n = unit.max() + 1
    weight = np.random.default_rng(c["seed"]).multinomial(n, np.full(n, 1.0 / n), c["draws"]).astype(float)
    point, draws = [], []
    for p in (a, b):
        s = np.zeros((n, 28))
        np.add.at(s, unit, parts(y, p, x))
        point.append(combine(s.sum(0)))
        draws.append(combine(weight @ s))
    out = {}
    for k in point[0]:
        d = draws[0][k] - draws[1][k]
        out[k] = dict(difference=float(point[0][k] - point[1][k]), interval=np.percentile(d, [2.5, 97.5]).tolist())
        if margin and k in margin:
            out[k]["interval90"] = np.percentile(d, [5, 95]).tolist()
            out[k]["p_equivalent"] = float((1 + max((d >= margin[k]).sum(), (d <= -margin[k]).sum())) / (c["draws"] + 1))
    return out
