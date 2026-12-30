"""Extreme values of one hour (tensions, breaking load, offset, pitch) and distance of a case to the training data."""
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from wemlp.mooring import M

from . import CFG, model_file

C = CFG["extremes"]
PER_LINE = ("tension", "tension_999")        # kN, maximum and 99.9 % quantile per line
TARGETS = (*PER_LINE, "utilization", "offset", "dynamic_offset", "pitch")      # largest tension over breaking load, m, m, deg


def breaking_load(x):
    """Minimum breaking load of the chains (n, 3) in kN."""
    d = x[:, [1, 5, 9]] / M["diameter_factor"]
    return CFG["breaking_load"] * d ** 2 * (44.0 - 80.0 * d)


def tables(f):
    """Feature tables for the turbines (n, columns) and the lines (n, 3, columns)."""
    node, x, g = f["node"], f["x"], f["g"]
    static, dynamic, line, coupled = (np.stack(list(f[k].values()), -1) for k in ("static", "dynamic", "line", "coupled"))
    every, strength = np.concatenate([line, static, dynamic], -1), breaking_load(x)
    shared = np.c_[g, np.stack(list(node.values()), 1), np.hypot(node["mp_surge_wmz"], node["mp_sway_wmz"]), np.hypot(node["mp_surge_amb"], node["mp_sway_amb"])]
    turbine = np.c_[x[:, 12:18], shared, strength.min(1), strength.mean(1), static.max(1), static.mean(1), every.max(1), every.mean(1), coupled.max(1)]
    shared = np.c_[shared, static.max(1), static.mean(1), coupled.max(1)]
    return turbine, np.concatenate([static, dynamic, every, coupled, strength[..., None], np.repeat(shared[:, None], 3, 1)], -1)


def _limited(z):
    return np.clip(z, -6.0, 6.0)


def _models(seed):
    def scaled(model):
        return make_pipeline(StandardScaler(), FunctionTransformer(_limited), model)
    return [HistGradientBoostingRegressor(**C["boosting"], random_state=seed), scaled(MLPRegressor(**C["network"], random_state=seed)),
            scaled(RidgeCV(np.logspace(0, 5, 21)))]


def _weights(p, y):
    """Non-negative weights with sum one for the smallest squared error."""
    m = p.shape[1]
    return minimize(lambda w: ((p @ w - y) ** 2).mean() + 1e-4 * ((w - 1.0 / m) ** 2).sum(), np.full(m, 1.0 / m), bounds=[(0.0, 1.0)] * m,
                    constraints=dict(type="eq", fun=lambda w: w.sum() - 1.0)).x


def _bound(p, mean, y):
    """95 % quantile of the error in units of the spread between the models."""
    return float(np.quantile((y - mean) / (p.std(1) + C["floor"]), min(1.0, 0.95 * (1.0 + 1.0 / len(y)))))


def situation(f):
    """14 quantities that describe how close a case is to the training data."""
    x, g, node, s = f["x"], f["g"], f["node"], f["static"]
    d, radius, length = x[:, [1, 5, 9]] / M["diameter_factor"], x[:, [2, 6, 10]] * M["water_depth"], x[:, [3, 7, 11]] * M["water_depth"]
    return np.c_[g[:, [0, 3, 8, 9]], d.min(1), d.max(1), radius.mean(1), (length / radius).mean(1), node["u_eff_bg"], node["ti_eff_gcl"],
                 np.hypot(node["mp_surge_wmz"], node["mp_sway_wmz"]), np.maximum(node["mp_dsway_wake"], 0.5), s["wake_T_tot_mn"].max(1),
                 s["wake_decl_deg"].max(1)]


class Extremes:
    """Gradient boosting, a small network and ridge regression for the logarithm of each extreme value."""

    def fit(self, f, y, fold):
        """Train on features without RAFT; y: measured values by target, fold: fold of each turbine. Returns the errors on held-out farms."""
        self.models, self.weights, self.bounds, report = {}, {}, {}, {}
        for name, truth in y.items():
            x, part, log = tables(f)[name in PER_LINE], np.repeat(fold, 3) if name in PER_LINE else fold, np.log(truth.ravel())
            x = x.reshape(len(log), -1)
            p, mean, upper, self.models[name] = np.zeros((len(log), 3)), np.zeros(len(log)), np.zeros(len(log)), []
            for k in np.unique(fold):
                held = part == k
                self.models[name].append([m.fit(x[~held], log[~held]) for m in _models(200 + int(k))])
                p[held] = np.stack([m.predict(x[held]) for m in self.models[name][-1]], 1)
            for k in np.unique(fold):                               # combination and bound without the fold itself
                held = part == k
                w = _weights(p[~held], log[~held])
                mean[held] = p[held] @ w
                upper[held] = mean[held] + _bound(p[~held], p[~held] @ w, log[~held]) * (p[held].std(1) + C["floor"])
            self.weights[name] = _weights(p, log)
            self.bounds[name] = _bound(p, mean, log), _bound(p[:, [0, 2]], p[:, [0, 2]] @ list(C["search"].values()), log)
            report[name] = errors(truth, np.exp(mean).reshape(truth.shape)) | dict(coverage=100.0 * float((log <= upper).mean()))
        s = situation(f)
        self.mean, self.std = s.mean(0), np.maximum(s.std(0), 1e-6)
        self.precision = LedoitWolf().fit((s - self.mean) / self.std).precision_
        self.typical = float(np.quantile(self.distance(f), 0.99))
        return report

    def predict(self, f, search=False):
        """Value and upper 95 % bound of each target; `search` uses only boosting and ridge regression, which never extrapolate wildly."""
        both, out = tables(f), {}
        for name, bag in self.models.items():
            x = both[name in PER_LINE]
            shape, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
            use, w = ([0, 2], list(C["search"].values())) if search else ([0, 1, 2], self.weights[name])
            p = np.stack([np.mean([np.clip(models[i].predict(x), -12.0, 12.0) for models in bag], 0) for i in use], 1)
            out[name] = tuple(np.exp(p @ w + q * (p.std(1) + C["floor"])).reshape(shape) for q in (0.0, self.bounds[name][search]))
        return out

    def distance(self, f):
        """Mahalanobis distance of each turbine to the training data."""
        z = (situation(f) - self.mean) / self.std
        return np.sqrt(np.maximum((z @ self.precision * z).sum(1), 0.0))

    def save(self, folder):
        joblib.dump(self, Path(folder) / CFG["files"]["extremes"], compress=3)

    @staticmethod
    def load(folder):
        """Saved models or None; they are not part of the published model files."""
        path = model_file(folder, "extremes")
        return path and joblib.load(path)


def errors(y, p):
    """Root mean square error over the mean value and mean relative error in %."""
    return dict(NRMSE=100.0 * float(np.sqrt(((p - y) ** 2).mean()) / y.mean()), MAPE=100.0 * float((np.abs(p - y) / y).mean()))
