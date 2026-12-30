"""Gradient boosting on the physical features, combination with the compact graph network and extreme loads."""
import math
import sys
import types

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

from . import CFG, model_file
from .graph import GLOBAL, is_slack
from .metrics import log_damage
from .model import Network
from .physics import DOF
from .wakes import sigmoid

TURBINE = [0, 1, 2, 3, 4, 5, 9, 10, 11]     # targets per turbine, 6 to 8 are the lines
FOR_LINES = """u_eff_bg ti_eff_gcl thrust_eff_bg_mn delta_u_bg max_overlap_ti sum_single_du_frac mp_surge_wmz mp_sway_wmz mp_yaw_wmz
    wake_K_xx_knm wake_K_yy_knm wave_steepness wave_power_proxy wind_wave_ratio Tp_over_Tsurge Tp_over_Tsway raft_pose_wake_surge
    raft_pose_wake_sway raft_pose_wake_heave raft_pose_wake_pitch raft_pose_wake_yaw""".split() + [f"raft_std_wake_{q}" for q in DOF]


def tables(f):
    """Feature tables for the turbine targets (n, columns) and the lines (3 n, columns), line by line."""
    x, g, node = f["x"], f["g"], np.stack(list(f["node"].values()), 1)
    motion = x[:, 21:27] if x.shape[1] >= 27 else np.zeros((len(x), 6))
    turbine = np.c_[g[:, [0, 3, 4, 5, 6, 7, 8, 9]], x[:, 15:18], motion, node]
    shared = np.c_[g[:, GLOBAL], np.stack([f["node"][k] for k in FOR_LINES], 1), node[:, -69:]]      # last 69: modules 5 and 6a
    line = np.stack([v for k in ("static", "dynamic", "line", "static", "dynamic", "coupled") for v in f[k].values()], -1).astype(np.float32)
    rows = []
    for i in range(3):
        a, b = line[:, (i + 1) % 3], line[:, (i + 2) % 3]
        rows.append(np.c_[line[:, i], (line[:, i] - line.mean(1))[:, -64:], (0.5 * (a + b))[:, -64:], np.maximum(a, b)[:, -64:], shared])
    return turbine.astype(np.float32), np.concatenate(rows).astype(np.float32)


def fit(f, y, settings="tuned", seeds=(0, 1, 2)):
    """Three boosted models per turbine target and three for all lines together."""
    turbine, line = tables(f)

    def bag(x, t):
        return [HistGradientBoostingRegressor(**CFG["boosting"][settings], early_stopping=False, random_state=42 + 97 * s).fit(x, t)
                for s in seeds]
    return dict(plat_models={j: bag(turbine, np.log10(np.maximum(y[:, j], 1.0)) if j < 6 else y[:, j]) for j in TURBINE},
                ft_models=bag(line, np.log10(np.maximum(y[:, 6:9].T.ravel(), 0.1))))


def predict(models, f):
    turbine, line = tables(f)
    out = np.zeros((len(turbine), 12))
    for j, bag in models["plat_models"].items():
        out[:, j] = np.mean([m.predict(turbine) for m in bag], 0)
    out[:, :6] = np.maximum(10.0 ** out[:, :6], 1.0)
    out[:, 0] = np.minimum(out[:, 0], 15500.0)
    out[:, 6:9] = np.maximum(10.0 ** np.mean([m.predict(line) for m in models["ft_models"]], 0), 0.1).reshape(3, -1).T
    return out


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class Stacker:
    """Weighted combination of several predictions (n, 12, m); the lines have weights for slack, low and high loads."""

    def __init__(self):
        self.w_lin_, self.scale_l5_, self.ft_params_ = {}, {}, None

    def fit(self, p, y, diameter, slack):
        c, m = CFG["stacker"], p.shape[2]
        for j in TURBINE:
            base = max(((p[:, j] - y[:, j, None]) ** 2).mean(0).min(), 1e-12)

            def error(z):
                w = _softmax(z)
                return ((p[:, j] @ w - y[:, j]) ** 2).mean() / base + c["shrink"] * (w ** 2).sum()
            self.w_lin_[j] = w = _softmax(minimize(error, np.zeros(m), method="BFGS").x)
            if 1 <= j <= 5:
                q = p[:, j] @ w
                self.scale_l5_[j] = float(np.clip((q * y[:, j]).sum() / max((q ** 2).sum(), 1e-12), 0.97, 1.03))
        line, truth = np.maximum(p[:, 6:9], 0.1), np.maximum(y[:, 6:9], 0.1)
        critical = log_damage(truth, diameter).max(1)

        def error(z):
            q = np.maximum(self._lines(line, slack, z), 0.1)
            parts = (np.sqrt(((q - truth) ** 2).mean()) / truth.mean(), (np.abs(q - truth) / truth).mean(),
                     np.sqrt(((np.log10(q) - np.log10(truth)) ** 2).mean()), np.sqrt(((log_damage(q, diameter).max(1) - critical) ** 2).mean()))
            return float(np.dot(c["weights"], parts)) + c["shrink_lines"] * (z ** 2).mean()
        self.ft_params_ = minimize(error, np.zeros(3 * m + 5), method="L-BFGS-B", options=dict(maxiter=400)).x
        return self

    @staticmethod
    def _lines(p, slack, z):
        m, log = p.shape[2], np.log(p)
        high = sigmoid((np.median(log, -1) - math.log(CFG["stacker"]["load"])) / 0.65)
        weight, bias, mix = [_softmax(v) for v in z[:3 * m].reshape(3, m)], np.clip(z[3 * m:3 * m + 3], -0.15, 0.15), sigmoid(np.clip(z[-2:], -4.0, 4.0))

        def mean(i, share):                          # between the geometric and the arithmetic mean
            return (1.0 - share) * np.exp(log @ weight[i] + bias[i]) + share * (p @ weight[i]) * math.exp(bias[i])
        return np.where(slack, mean(0, mix[0]), (1.0 - high) * mean(1, 0.0) + high * mean(2, mix[1]))

    def predict(self, p, slack):
        out = np.zeros(p.shape[:2])
        for j, w in self.w_lin_.items():
            out[:, j] = (p[:, j] @ w) * self.scale_l5_.get(j, 1.0)
        out[:, 6:9] = self._lines(np.maximum(p[:, 6:9], 0.1), slack, self.ft_params_)
        return out


def load(path):
    """Read a model file, also the published ones, whose stacker was saved under its former module name."""
    old = types.ModuleType("models.floating_park_v2")
    old.RegimeGatedStacker = Stacker
    sys.modules.update({"models": types.ModuleType("models"), old.__name__: old})
    try:
        return joblib.load(path)
    finally:
        del sys.modules["models"], sys.modules[old.__name__]


class Verification:
    """Verification model: compact graph network and boosting, combined by the stacker."""

    def __init__(self, folder):
        self.net, parts = Network(model_file(folder, "gnn")), load(model_file(folder, "boosting"))
        self.boosting, self.stacker, c = parts["hgbr_models"], parts["stacker"], parts["conformal"]
        self.factors = c.get("v2lite_plus_hgbr", c)

    def members(self, f):
        return np.stack([self.net(f), predict(self.boosting, f)], -1)

    def __call__(self, f):
        return self.stacker.predict(self.members(f), is_slack(f))
