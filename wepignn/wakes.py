"""Module 1: inflow and rotor loads behind other turbines from seven PyWake models. The wind blows along +x."""
import functools
import math

import numpy as np
from wemlp.turbine import AREA, T, ct, thrust as thrust_n

from . import CFG

F, W = CFG["farm"], CFG["wakes"]
D, HUB = F["rotor_diameter"], F["hub_height"]
RHO, RATED = T["air_density"], T["rated_wind"]
U_TAB = np.r_[0.0, 2.99, T["ct_wind"], 25.01, 50.0]
CT_TAB = np.r_[0.0, 0.0, T["ct"], 0.0, 0.0]
P_TAB = np.minimum(0.5 * RHO * AREA * T["power_coefficient"] * U_TAB ** 3 / 1e3, T["rated_power"]) * ((U_TAB >= 3) & (U_TAB <= 25))
OP = {k: np.r_[v, [v[-1]] * (len(T["operation"]["wind"]) - len(v))] for k, v in T["operation"].items()}

# Quadrature on the rotor disk: three rings of eight points
RING, AZIMUTH = np.array([0.3536, 0.6614, 0.9014]) * D / 2, np.arange(8) * math.pi / 4 + math.pi / 8
DY, DZ = np.outer(RING, np.cos(AZIMUTH)).ravel(), np.outer(RING, np.sin(AZIMUTH)).ravel()
WEIGHT = np.repeat([0.25 / 8, 0.375 / 8, 0.375 / 8], 8)


def gauss_hermite(n):
    """Nodes and weights for the mean of a function of a standard normal variable."""
    x, w = np.polynomial.hermite.hermgauss(n)
    return x * math.sqrt(2.0), w / math.sqrt(math.pi)


def moments(values, weights):
    mean = values @ weights
    return mean, np.sqrt(np.maximum((values - mean[:, None]) ** 2 @ weights, 0.0))


def interp_ct(u):
    return np.interp(np.clip(u, 0.0, 50.0), U_TAB, CT_TAB)


def thrust(u):
    """Rotor thrust [MN]."""
    return 0.5 * RHO * AREA * interp_ct(u) * np.clip(u, 0.0, 50.0) ** 2 / 1e6


def power(u):
    """Electrical power [MW]."""
    return np.interp(np.clip(u, 0.0, 50.0), U_TAB, P_TAB) / 1e3


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def single(columns):
    """Rounded to single precision, the precision of the stored training features."""
    return {k: np.asarray(v, np.float32).astype(float) for k, v in columns.items()}


@functools.lru_cache
def models(shear=False):
    """PyWake models by name; with `shear` only the first one, in a sheared inflow."""
    from py_wake import deficit_models, superposition_models, turbulence_models
    from py_wake.rotor_avg_models import CGIRotorAvg
    from py_wake.site import UniformSite
    from py_wake.site.shear import PowerShear
    from py_wake.wind_farm_models import PropagateDownwind
    from py_wake.wind_turbines import WindTurbine
    from py_wake.wind_turbines.power_ct_functions import PowerCtTabular
    rotor = WindTurbine(name="IEA15MW", diameter=D, hub_height=HUB, powerCtFunction=PowerCtTabular(U_TAB, P_TAB, "kW", CT_TAB))
    out = {}
    for name, (deficit, superposition, turbulence) in W["models"].items():
        k = {"k": W["expansion"][deficit]} if deficit in W["expansion"] else {}
        site = UniformSite(shear=PowerShear(h_ref=HUB, alpha=F["shear_exponent"])) if shear else UniformSite()
        out[name] = PropagateDownwind(
            site, rotor, getattr(deficit_models, deficit)(rotorAvgModel=CGIRotorAvg(W["rotor_points"]), **k),
            superpositionModel=getattr(superposition_models, superposition)(),
            turbulenceModel=getattr(turbulence_models, turbulence)())
        if shear:
            break
    return out


def solve(model, pos, ws, ti):
    """PyWake result, rotor-averaged wind speed and turbulence intensity per turbine."""
    sim = model(pos[:, 0], pos[:, 1], wd=270.0, ws=ws, TI=ti)
    return sim, np.clip(sim.WS_eff.values.ravel(), 0.5, 50.0), np.clip(sim.TI_eff.values.ravel(), 1e-4, 2.0)


def edges(pos):
    """Directed edges from every turbine to those downstream, and their distance, position, overlap and angle."""
    pos = np.asarray(pos, float)
    down, cross = (pos[None, :, k] - pos[:, None, k] for k in (0, 1))
    src, dst = np.nonzero((down > 0) & (np.abs(cross) <= F["max_crosswind"] * D))
    down, cross = down[src, dst], cross[src, dst]
    cross = cross - down * math.cos(2.5 * math.pi)      # 3e-16 instead of 0: the trees split aligned turbines at this rounding error
    overlap = np.exp(-cross ** 2 / (2.0 * (0.04 * down + 0.1 * D) ** 2))
    return np.array([src, dst]), single(dict(distance_D=np.hypot(down, cross) / D, downstream_D=down / D, crosswind_D=cross / D,
                                             overlap=overlap, angle_rad=np.arctan2(cross, down)))


def disk(sim, pos, u_ref=None, shift=0.0):
    """Moments of the wind field on the rotor disks at `pos`, laterally shifted; loads in MNm for thrust at u_ref."""
    from py_wake.flow_map import Points
    n, shift = len(pos), np.broadcast_to(shift, len(pos))
    points = Points(np.repeat(pos[:, 0] - 0.5, len(DY)), (pos[:, 1:2] + shift[:, None] + DY).ravel(), np.tile(HUB + DZ, n))
    return disk_moments(sim.flow_map(points).WS_eff.values.reshape(n, -1), u_ref)


def disk_moments(u, u_ref=None):
    mean, std = moments(u, WEIGHT)
    left, top, centre = DY > 0, DZ > 0, np.hypot(DY, DZ) < D / 4
    l, r = u[:, left].mean(1), u[:, ~left].mean(1)
    frozen = 0.5 * RHO * interp_ct(mean if u_ref is None else u_ref)[:, None] * u ** 2
    return dict(mean=mean, std=std, min=u.min(1), max=u.max(1), range=u.max(1) - u.min(1), lr=l - r,
                curv=u[:, centre].mean(1) - 0.5 * (l + r), tb=u[:, top].mean(1) - u[:, ~top].mean(1),
                du_dy=(u - mean[:, None]) * DY @ WEIGHT / (WEIGHT @ DY ** 2),
                mz=-AREA * (frozen * DY @ WEIGHT) / 1e6, my=AREA * (frozen * DZ @ WEIGHT) / 1e6,
                mz_local=-AREA * (0.5 * RHO * interp_ct(u) * u ** 2 * DY @ WEIGHT) / 1e6)


def circle_overlap(d, r):
    """Share of a rotor of radius 0.5 inside a circle of radius r at distance d."""
    d, area = np.abs(d), math.pi * 0.25
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 0.25 * np.arccos(np.clip((d ** 2 + 0.25 - r ** 2) / d, -1.0, 1.0))
        b = r ** 2 * np.arccos(np.clip((d ** 2 + r ** 2 - 0.25) / (2.0 * d * r), -1.0, 1.0))
        c = 0.5 * np.sqrt(np.maximum((-d + 0.5 + r) * (d + 0.5 - r) * (d - 0.5 + r) * (d + 0.5 + r), 0.0))
        part = np.clip((a + b - c) / area, 0.0, 1.0)
    return np.select([d + 0.5 <= r, d + r <= 0.5, d < 0.5 + r], [1.0, (r / 0.5) ** 2, part], 0.0)


def features(pos, g, link, attr):
    """107 features per turbine and 27 per wake edge from positions, global features and edges."""
    n, ws, ti, (src, dst) = len(pos), g[0], g[3], link
    result = {k: solve(m, pos, ws, ti) for k, m in models().items()}
    sim, u, t = ({k: r[i] for k, r in result.items()} for i in range(3))
    ub, tb = u["bg"], t["bg"]
    ones = np.ones(n)
    six = np.array([v for k, v in u.items() if k != "bg_max"])

    # Wake edges
    dist, down, cross = attr["distance_D"], np.maximum(attr["downstream_D"], 1e-3), attr["crosswind_D"]
    cs, us, ts = np.clip(interp_ct(ub)[src], 0.01, 0.99), ub[src], tb[src]
    root = np.sqrt(1.0 - cs)
    eps, k = 0.2 * np.sqrt(0.5 * (1.0 + root) / root), 0.3837 * ts + 0.003678
    s_bg, s = W["expansion"]["BastankhahGaussianDeficit"] * down + eps, k * down + eps
    ov_bg, ov = np.exp(-0.5 * (cross / s_bg) ** 2), np.exp(-0.5 * (cross / s) ** 2)
    du_bg, du = ((1.0 - np.sqrt(np.maximum(1.0 - cs / (8.0 * w ** 2), 0.0))) * o for w, o in ((s_bg, ov_bg), (s, ov)))
    deflection = W["meander_spread"] * W["lateral_turbulence"] * ti * (down * D)
    edge = dict(
        distance_D=dist, downstream_D=down, crosswind_D=cross, overlap_orig=attr["overlap"], angle_rad=attr["angle_rad"],
        abs_crosswind_D=np.abs(cross), inv_downstream_D=1.0 / down, inv_distance_D=1.0 / np.maximum(dist, 1e-3),
        sigma_bg_D=s_bg, sigma_niay_D=s, cross_over_sigma_niay=cross / s, overlap_bg=ov_bg, overlap_niay=ov,
        circle_overlap_niay=circle_overlap(cross, 0.5 + k * down),
        half_disk_asym_niay=np.exp(-0.5 * ((cross + 0.25) / s) ** 2) - np.exp(-0.5 * ((cross - 0.25) / s) ** 2),
        shear_deriv_niay=-cross / s ** 2 * ov, curv_deriv2_niay=((cross / s) ** 2 - 1.0) / s ** 2 * ov,
        du_edge_bg_frac=du_bg, du_edge_niay_frac=du,
        ti_add_edge_ch=0.73 * np.maximum(0.5 * (1.0 - root), 1e-4) ** 0.8325 * max(ti, 1e-3) ** 0.0325 * down ** -0.32 * ov,
        ti_add_edge_gcl=0.29 * down ** (-1.0 / 3.0) * np.sqrt(1.0 - root) * ov_bg,
        u_ratio_src=us / ws, ct_src=cs, thrust_ratio_src=thrust(ub)[src] / (thrust_n(ws) / 1e6), ti_eff_src=ts,
        tau_adv_s=down * D / np.maximum(us, 1.0), meander_ratio_sigma_m_over_w=deflection / D / np.maximum(s, 1e-3))

    # Sums over the upstream turbines
    def total(w):
        return np.bincount(dst, w, n)
    n_up, near = total(None), np.full(n, np.inf)
    np.minimum.at(near, dst, np.where(ov > 0.05, down, np.inf))
    max_ov, max_du, depth = np.zeros((3, n))
    np.maximum.at(max_ov, dst, ov)
    np.maximum.at(max_du, dst, du_bg)
    for i in np.argsort(pos[:, 0], kind="stable"):
        depth[i] = 1.0 + depth[src[dst == i]].max() if n_up[i] else 0.0
    sum_du, sum_sq, w = total(du_bg), total(du_bg ** 2), total(ov + 1e-6)
    sideways, sideways_abs = (np.where(sum_du > 1e-6, total(du * c) / np.maximum(sum_du, 1e-6), 0.0) for c in (cross, np.abs(cross)))
    sig_y = np.where(w > 0, total((ov + 1e-6) * deflection) / np.maximum(w, 1e-9), 0.0)

    # Rotor disk and meandering wake for waked turbines, uniform inflow for the others
    waked = np.flatnonzero(n_up)
    centre = dict.fromkeys(disk_moments(ones[:1, None] * WEIGHT), 0.0)
    disks = {k: np.zeros(n) for k in centre} | {k: ub.copy() for k in ("mean", "min", "max")}
    niay = {k: np.zeros(n) for k in ("std", "lr", "mz")}
    z, p = gauss_hermite(5)
    load = {k: (v.copy(), np.zeros(n)) for k, v in dict(u=ub, fx=thrust(ub), mz=0 * ub, p=power(ub)).items()}
    slope = {k: np.zeros(n) for k in ("u", "fx", "mz")}
    if len(waked):
        at, width = pos[waked], np.maximum(sig_y[waked], 1.0)
        middle = disk(sim["bg"], at, ub[waked])
        for k in disks:
            disks[k][waked] = middle[k]
        second = disk(sim["niay"], at, u["niay"][waked])
        for k in niay:
            niay[k][waked] = second[k]
        q = [middle if i == 2 else disk(sim["bg"], at, shift=z[i] * width) for i in range(5)]
        mean = np.array([m["mean"] for m in q]).T
        quad = dict(u=mean, fx=thrust(mean), mz=np.array([m["mz"] for m in q]).T, p=power(mean))
        for k, v in quad.items():
            load[k][0][waked], load[k][1][waked] = moments(v, p)
        for k in slope:
            slope[k][waked] = (quad[k][:, 3] - quad[k][:, 1]) / (2.0 * z[3] * width / D)

    # Turbine features
    sigma = {"amb": ti * ws * ones, "gcl": tb * ub, "ch": t["niay"] * u["niay"]}
    z, p = gauss_hermite(11)
    gust = {}
    for k, mean, s in (("amb", ws * ones, sigma["amb"]), ("eff", ub, sigma["gcl"])):
        v = np.maximum(mean[:, None] + s[:, None] * z, 0.0)
        gust[k] = moments(thrust(v), p) + moments(power(v), p)
    t_amb, t_eff, t_niay = thrust_n(ws) / 1e6 * ones, thrust(ub), thrust(u["niay"])
    gradient = [(thrust(v + 0.05) - thrust(np.maximum(v - 0.05, 0.0))) / np.maximum(v + 0.05 - np.maximum(v - 0.05, 0.0), 1e-6)
                for v in (ws * ones, ub)]
    pitch, speed = (np.interp(ub, OP["wind"], OP[k]) for k in ("pitch", "speed"))
    region = sigmoid(10.0 * (ub - RATED))
    node = {f"u_eff_{k}": v for k, v in u.items()} | dict(
        u_eff_mean6=six.mean(0), u_eff_spread6=six.std(0), delta_u_bg=ub - ws, u_ratio_bg=ub / ws, delta_u_niay=u["niay"] - ws,
        u_ratio_niay=u["niay"] / ws, multi_wake_extra_du=u["bg_max"] - ub, ti_eff_gcl=tb, ti_eff_ch=t["niay"], ti_eff_stf=t["zong"],
        delta_ti_gcl=tb - ti, ti_ratio_gcl=tb / max(ti, 1e-4), ti_add_gcl=np.sqrt(np.maximum(tb ** 2 - ti ** 2, 0.0)))
    for k, v in (("ch", t["niay"]), ("stf", t["zong"])):
        node |= {f"delta_ti_{k}": v - ti, f"ti_add_{k}": np.sqrt(np.maximum(v ** 2 - ti ** 2, 0.0))}
    node |= dict(
        sigma_u_amb=sigma["amb"], sigma_u_eff_gcl=sigma["gcl"], sigma_u_eff_ch=sigma["ch"], ct_eff_bg=interp_ct(ub),
        delta_ct_bg=interp_ct(ub) - ct(ws), thrust_amb_mn=t_amb, thrust_eff_bg_mn=t_eff, delta_thrust_bg_mn=t_eff - t_amb,
        thrust_ratio_bg=t_eff / np.maximum(t_amb, 1e-4), thrust_eff_niay_mn=t_niay, delta_thrust_niay_mn=t_niay - t_amb,
        dT_dU_amb_mn_per_ms=gradient[0], dT_dU_eff_mn_per_ms=gradient[1], sigma_T_lin_amb_mn=np.abs(gradient[0]) * sigma["amb"],
        sigma_T_lin_eff_mn=np.abs(gradient[1]) * sigma["gcl"], signed_sigma_T_eff_mn=gradient[1] * sigma["gcl"],
        gh_T_mean_amb_mn=gust["amb"][0], gh_T_std_amb_mn=gust["amb"][1], gh_T_mean_eff_mn=gust["eff"][0],
        gh_T_std_eff_mn=gust["eff"][1], gh_P_mean_eff_mw=gust["eff"][2], gh_P_std_eff_mw=gust["eff"][3],
        power_ratio_eff=gust["eff"][2] / np.maximum(gust["amb"][2], 1e-3), region_eff_bg=region,
        crossed_rated_flag=1.0 / (1.0 + math.exp(-10.0 * (ws - RATED))) - region, dist_rated_eff=ub - RATED,
        abs_dist_rated_eff=np.abs(ub - RATED), pitch_eff_deg=pitch, delta_pitch_deg=pitch - np.interp(ws, OP["wind"], OP["pitch"]),
        omega_eff_rpm=speed, delta_omega_rpm=speed - np.interp(ws, OP["wind"], OP["speed"]))
    node |= {f"disk_u_{k}_bg": disks[k] for k in ("mean", "std", "min", "max", "range", "lr")}
    node |= dict(
        abs_disk_u_lr_bg=np.abs(disks["lr"]), disk_u_lr_norm=disks["lr"] / np.maximum(ub, 0.5), disk_u_curv_bg=disks["curv"],
        disk_u_tb_bg=disks["tb"], disk_du_dy_bg=disks["du_dy"], mz_wake_frozen_mnm=disks["mz"], mz_wake_local_ct_mnm=disks["mz_local"],
        my_wake_tilt_mnm=disks["my"], disk_u_std_niay=niay["std"], disk_u_lr_niay=niay["lr"], mz_wake_frozen_niay_mnm=niay["mz"],
        sigma_y_meander_m=sig_y, sigma_y_meander_D=sig_y / D, meander_E_u_eff=load["u"][0], meander_Std_u_eff=load["u"][1],
        meander_u_smear=load["u"][0] - ub, meander_TI_eff=load["u"][1] / np.maximum(load["u"][0], 0.5),
        meander_E_Fx_mn=load["fx"][0], meander_Std_Fx_mn=load["fx"][1], meander_Fx_smear_mn=load["fx"][0] - t_eff,
        meander_E_Mz_mnm=load["mz"][0], meander_Std_Mz_mnm=load["mz"][1], meander_E_P_mw=load["p"][0], meander_Std_P_mw=load["p"][1],
        dU_eff_dy_ms_per_D=slope["u"], abs_dU_eff_dy=np.abs(slope["u"]), dT_eff_dy_mn_per_D=slope["fx"],
        abs_dT_eff_dy=np.abs(slope["fx"]), dMz_dy_mnm_per_D=slope["mz"], abs_dMz_dy=np.abs(slope["mz"]),
        f_meander_hz=np.where(n_up > 0, ub / (2.0 * W["meander_constant"] * D), 0.0))
    node |= dict(
        ti_eff_gcl_plus_meander=np.hypot(tb, node["meander_TI_eff"]), is_waked_any=n_up > 0, n_upstream_total=n_up,
        n_upstream_close=total((down < 8.0) & (np.abs(cross) < 1.5)), n_upstream_direct=total(np.abs(cross) < 0.75),
        n_downstream_total=np.bincount(src, None, n), farm_row_depth=depth, inv_min_down_D=1.0 / near, max_overlap_ti=max_ov,
        sum_overlap_ti=total(ov), signed_cross_weighted_D=sideways, abs_cross_weighted_D=sideways_abs, max_single_du_frac=max_du,
        sum_single_du_frac=sum_du, n_eff_wakes=np.where(sum_sq > 1e-10, sum_du ** 2 / np.maximum(sum_sq, 1e-10), 0.0))
    return single(node), single(edge)
