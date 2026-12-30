"""Conformal intervals, separately for taut and slack lines, and safety factors for the design search."""
import numpy as np

from .metrics import log_damage

LOG = np.arange(1, 9)                       # targets with relative errors, the others are absolute
FLOOR, FLOOR_SHARE, MIN_GROUP = 0.04, 0.20, 25


def _score(y, pred, members, floor):
    """Signed residuals divided by the spread of the ensemble members."""
    spread, residual = members.std(-1) + floor, y - pred
    log = [np.log(np.maximum(v[:, LOG], 0.1)) for v in (y, pred, members)]
    spread[:, LOG] = log[2].std(-1) + FLOOR
    residual[:, LOG] = log[0] - log[1]
    return residual / spread, spread


def _quantile(v, level):
    return float(np.quantile(v, min(1.0, level * (1.0 + 1.0 / v.size))))


def fit(y, pred, members, slack, level=0.95):
    """Calibrate on held-out predictions (n, 12) of an ensemble with members (n, 12, m)."""
    floor = np.zeros(12)
    for j in (0, 9, 10, 11):
        floor[j] = FLOOR_SHARE * max(np.std(y[:, j] - pred[:, j]), 1e-6)
    score, out = _score(y, pred, members, floor)[0], dict(floor=floor)
    for name, s in (("two_sided", np.abs(score)), ("upper", score)):
        q = np.array([_quantile(s[:, 6:9] if j in (6, 7, 8) else s[:, j], level) for j in range(12)])
        group = [_quantile(s[:, 6:9][m], level) if m.sum() >= MIN_GROUP else q[6] for m in (~slack, slack)]
        out[name] = dict(all=q, taut=group[0], slack=group[1])
    return out


def interval(c, pred, members, slack):
    """Lower and upper bound of the two-sided interval and one-sided upper bound."""
    spread = _score(pred, pred, members, c["floor"])[1]
    out = []
    for side, name in ((-1, "two_sided"), (1, "two_sided"), (1, "upper")):
        q = np.repeat(c[name]["all"][None], len(pred), 0)
        q[:, 6:9] = np.where(slack, c[name]["slack"], c[name]["taut"])
        v = pred + side * q * spread
        v[:, LOG] = np.maximum(pred[:, LOG], 0.1) * np.exp(side * q[:, LOG] * spread[:, LOG])
        out.append(v)
    out[0][:, 0] = np.maximum(out[0][:, 0], 0.0)
    return out


def factors(y, pred, x, farm):
    """95 % factors: line load of a turbine, damage of a line averaged over the farm (c95), absolute errors of all targets."""
    line, truth, farm = np.maximum(pred[:, 6:9], 0.1), y[:, 6:9], np.unique(farm, return_inverse=True)[1]
    damage = [np.stack([np.bincount(farm, v) for v in 10.0 ** log_damage(q, x[:, [1, 5, 9]]).T]) for q in (truth, line)]
    return dict(q95_ft_mult=float(np.quantile(truth / line, 0.95)), life_conformal_mult=float(np.quantile(damage[0] / damage[1], 0.95)),
                abs_q95_12=np.quantile(np.abs(y - pred), 0.95, axis=0).tolist())
