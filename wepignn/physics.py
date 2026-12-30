"""Modules 2 to 6a: mooring statics, frequency-domain dynamics, line features, relocation and yaw coupling."""
import contextlib
import functools
import io
import math

import numpy as np
from wemlp.mooring import DROP, M
from wemlp.raft import calibrated, R as RAFT
from wemlp.turbine import ct, median_sea, thrust as thrust_n

from . import CFG, wakes
from .wakes import DZ, HUB, RATED, D, sigmoid, single

P, G, RHO, DEPTH, ARM = CFG["platform"], RAFT["gravity"], RAFT["water_density"], M["water_depth"], M["fairlead_radius"]
DOF = ["surge", "sway", "heave", "roll", "pitch", "yaw"]
DOF_UNIT = ["dx_knm", "dy_knm", "dz_knm", "droll_kndeg", "dpitch_kndeg", "dyaw_kndeg"]
STIFFNESS = ("K_xx_knm K_yy_knm K_xy_knm K_zz_knm K_yaw_mnmrad K_xyaw_mnrad K_yyaw_mnrad coup_xy coup_xyaw K_h_min_knm K_h_max_knm "
             "K_h_aniso T_surge_s T_sway_s T_yaw_s").split()
LINE_STATE = ("T_tot_mn T_hor_mn T_ver_mn decl_deg k_par_knm log10_k_par k_perp_knm k_par_over_eal LBot_m L_susp_m frac_grounded "
              "slack_margin is_grounded stress_mpa T_over_weight log10_T_tot_mn chain_wave_inert_kn chain_wave_drag_kn "
              "log10_chain_wave_dyn_kn chain_heave_weight_kn slack_heavy_idx").split()


def log10(x, floor=1e-3):
    return np.log10(np.maximum(x, floor))


def chain(x):
    """Line properties (n, 3) from the 12 mooring features: heading from +x [rad], sizes [m], weight in water [N/m]."""
    heading, d, radius, length = np.moveaxis(np.asarray(x, float)[:, :12].reshape(-1, 3, 4), 2, 0)
    nominal = d / M["diameter_factor"]
    mass = M["mass_factor"] * nominal ** 2
    return dict(angle=np.radians((90.0 - heading) % 360.0), d=d, nominal=nominal, area=math.pi / 2 * nominal ** 2, mass=mass,
                stiffness=M["stiffness_factor"] * nominal ** 2, weight=(mass - RHO * math.pi / 4 * d ** 2) * G,
                radius=radius * DEPTH, length=length * DEPTH)


# Module 2: static equilibrium with MoorPy

def system(c):
    """MoorPy system for the line properties c of one turbine; the platform can only drift and yaw."""
    import moorpy
    ms = moorpy.System(depth=DEPTH)
    body = ms.addBody(0, np.zeros(6), AWP=M["static"]["waterplane_area"], rM=np.array([0.0, 0.0, M["static"]["metacentre"]]))
    for i in range(3):
        a, name = c["angle"][i], f"c{i}"
        ms.setLineType(dnommm=c["nominal"][i] * 1e3, material="chain", name=name)
        ms.lineTypes[name].update(d_vol=c["d"][i], m=c["mass"][i], EA=c["stiffness"][i], w=c["weight"][i])
        ends = [ms.addPoint(1, [r * math.cos(a), r * math.sin(a), -z])
                for r, z in ((c["radius"][i], DEPTH), (ARM, M["fairlead_depth"]))]
        body.attachPoint(ends[1].number, ends[1].r)
        ms.addLine(c["length"][i], name, pointA=ends[0].number, pointB=ends[1].number)
    ms.initialize()
    return ms


def equilibrium(c, fx, mz=0.0):
    """Equilibrium under thrust [N] and yaw moment [Nm]; falls back to finite differences and load steps."""
    for steps, finite in ((1, False), (1, True), (4, False), (8, True)):
        ms = system(c)
        try:
            for i in range(1, steps + 1):
                ms.bodyList[0].f6Ext = i / steps * np.array([fx, 0.0, 0.0, 0.0, 0.0, mz])
                try:
                    ms.solveEquilibrium3(DOFtype="free", finite_difference=finite)
                except Exception:
                    if steps < 8:
                        raise
                    ms.solveEquilibrium3(DOFtype="free", no_fail=True)
            break
        except Exception:                                # MoorPy raises its own SolveError
            continue
    return ms


def periods(stiffness):
    """Natural periods [s] of surge, sway and yaw, each mode assigned to the motion that dominates it."""
    mass = np.array([P["surge_mass"], P["sway_mass"], P["yaw_inertia"]])
    k = stiffness[np.ix_([0, 1, 5], [0, 1, 5])]
    w2, modes = np.linalg.eigh(0.5 * (k + k.T) / np.sqrt(np.outer(mass, mass)))
    out, free = [], [0, 1, 2]
    for dof in range(3):
        pick = max(free, key=lambda m: modes[dof, m] ** 2)
        free.remove(pick)
        out.append(np.clip(2.0 * math.pi / math.sqrt(max(w2[pick], 1e-8)), 10.0, 600.0))
    return out


def static_state(ms, c, hs, tp):
    """Pose, line state (3, 21), tension change per platform motion (3, 7) and platform stiffness (15)."""
    pose, omega, a = np.array(ms.bodyList[0].r6), 2.0 * math.pi / max(tp, 1.0), 0.5 * max(hs, 0.0)
    out = []
    for i, line in enumerate(ms.lineList):
        length, weight, d, mass = (c[q][i] for q in ("length", "weight", "d", "mass"))
        total, fb, a_end, b_end = float(np.atleast_1d(line.TB)[-1]), np.array(line.fB), np.array(line.rA), np.array(line.rB)
        hor, ver, span = math.hypot(fb[0], fb[1]), abs(fb[2]), math.hypot(*(b_end - a_end)[:2])
        bed = float(np.clip(np.nan_to_num(line.LBot, posinf=0.0), 0.0, length))
        free, along, force = length - bed, (b_end - a_end)[:2] / max(span, 1e-9), []
        for shift in (0.1, 0.0):                         # stiffness along the line for 0.1 m fairlead motion
            line.setEndPosition(b_end + np.r_[along * shift, 0.0], endB=1)
            line.staticSolve()
            force.append(np.array(line.fB)[:2] @ along)
        stiff = max((force[1] - force[0]) / 0.1, 0.0) / 1e3
        inertia = (mass + RHO * math.pi / 4 * d ** 2) * free * a * omega ** 2 / 1e3
        drag = 0.5 * RHO * M["moordyn"]["cd"] * d * free * (a * omega) ** 2 / 1e3
        out.append([total / 1e6, hor / 1e6, ver / 1e6, math.degrees(math.atan2(ver, max(hor, 1e-6))), stiff, math.log10(stiff + 1.0),
                    hor / max(span, 1e-6) / 1e3, stiff / max(c["stiffness"][i] / length / 1e3, 1e-6), bed, free, bed / length,
                    (length - math.dist(a_end, b_end)) / length, bed > 1.0, total / 1e6 / c["area"][i],
                    total / max(weight * DROP, 1.0), log10(total / 1e6), inertia, drag, math.log10(math.hypot(inertia, drag) + 1.0),
                    weight * a / 1e3, bed / length * mass / 720.69 / (math.log10(stiff + 1.0) + 0.5)])
    ms.bodyList[0].type = -1
    s, jac = ms.getCoupledStiffness(lines_only=True, tensions=True)
    jac = np.nan_to_num(jac[3:6] / 1e3, posinf=0.0, neginf=0.0) * np.r_[[1.0] * 3, [math.pi / 180.0] * 3]
    kx, ky, kz, kr = (max(s[q, q], 0.0) / u for q, u in ((0, 1e3), (1, 1e3), (2, 1e3), (5, 1e6)))
    kxy, kxr, kyr = 0.5 * (s[0, 1] + s[1, 0]) / 1e3, 0.5 * (s[0, 5] + s[5, 0]) / 1e6, 0.5 * (s[1, 5] + s[5, 1]) / 1e6
    lo, hi = np.maximum(np.linalg.eigvalsh(0.5 * (s[:2, :2] + s[:2, :2].T) / 1e3), 1e-3)
    platform = [kx, ky, kxy, kz, kr, kxr, kyr, kxy / math.sqrt(max(kx * ky, 1e-6)), kxr / math.sqrt(max(kx / 1e3 * kr, 1e-6)),
                lo, hi, hi / lo, *periods(s)]
    return pose[[0, 1, 5]] * [1.0, 1.0, 180.0 / math.pi], np.array(out, float), np.c_[jac, np.hypot(jac[:, 0], jac[:, 1])], np.array(platform)


@functools.lru_cache(4096)
def solved(mooring, hs, tp, fx, mz=0.0):
    """Static state of a mooring given by its 12 features; stored because the turbines of a farm often share it."""
    c = {q: v[0] for q, v in chain([mooring]).items()}
    with contextlib.redirect_stdout(io.StringIO()):
        return static_state(equilibrium(c, fx, mz), c, hs, tp)


def kaimal(f, ws, ti):
    """Kaimal spectrum of the longitudinal turbulence at the frequency f [Hz]."""
    u, length = max(ws, 0.5), P["kaimal_length"]
    return 4.0 * length / u * (ti * u) ** 2 / (1.0 + 6.0 * f * length / u) ** (5.0 / 3.0)


def statics_of(mooring, k, g, a):
    """Module 2 for turbine k with its 12 mooring features and the module 1 features a: 84 platform and 67 line features."""
    ws, ti, hs, tp, mz = g[0], g[3], g[8], g[9], a["mz_wake_frozen_mnm"][k] * 1e6
    u, amb_force, force = a["u_eff_bg"][k], thrust_n(g[0]), thrust_n(a["u_eff_bg"][k])
    amb = wake = turned = solved(mooring, hs, tp, amb_force)
    if a["is_waked_any"][k] and (abs(force - amb_force) > 10.0 or abs(mz) > 1e3):
        wake = turned = solved(mooring, hs, tp, force)
        if abs(mz) > 1e3:
            turned = solved(mooring, hs, tp, force, mz)
    poses = dict(amb=amb[0], wake=wake[0], wmz=turned[0], dwake=wake[0] - amb[0], dmz=turned[0] - wake[0], dtot=turned[0] - amb[0])
    node = {}
    for name, v in poses.items():
        d, name = ("d", name[1:]) if name[0] == "d" else ("", name)
        node |= {f"mp_{d}{q}_{name}": x for q, x in zip(("surge", "sway", "yaw"), v)}
    for name, v in (("amb", amb[3]), ("wake", wake[3]), ("delta", wake[3] - amb[3])):
        node |= {f"{name}_{q}": x for q, x in zip(STIFFNESS, v)}
    stiff = dict(zip(STIFFNESS, wake[3]))
    t_surge, t_sway, t_yaw = (stiff[f"T_{q}_s"] for q in ("surge", "sway", "yaw"))
    dx, dyaw = a["meander_Std_Fx_mn"][k] * 1e3 / max(stiff["K_xx_knm"], 1.0), math.degrees(a["meander_Std_Mz_mnm"][k] / max(stiff["K_yaw_mnmrad"], 1.0))
    hs_med, tp_med = median_sea(ws)
    angle = np.degrees(chain([mooring])["angle"][0])
    gaps = np.diff(np.sort(angle), append=angle.min() + 360.0) % 360.0
    node |= dict(
        Tp_over_Tsurge=tp / t_surge, Tp_over_Tsway=tp / t_sway, Tp_over_Tyaw=tp / t_yaw,
        f_meander_times_Tsurge=a["f_meander_hz"][k] * t_surge, f_meander_times_Tyaw=a["f_meander_hz"][k] * t_yaw,
        qs_dx_meander_m=dx, qs_dyaw_meander_deg=dyaw, kaimal_psd_surge_amb=kaimal(1.0 / amb[3][12], ws, ti),
        kaimal_psd_surge_wake=kaimal(1.0 / t_surge, u, a["ti_eff_gcl"][k]), kaimal_psd_yaw_wake=kaimal(1.0 / t_yaw, u, a["ti_eff_gcl"][k]),
        hs_over_median=hs / max(hs_med, 0.1), delta_hs_median=hs - hs_med, tp_over_median=tp / max(tp_med, 0.5), delta_tp_median=tp - tp_med,
        wave_steepness=hs / max(1.56 * tp ** 2, 1e-3), wave_power_proxy=hs ** 2 * tp, wave_drift_proxy=hs ** 2 / max(tp ** 2, 1e-3),
        wind_wave_ratio=force / 1e6 / (0.05 * hs ** 2 + 0.1), min_gap_deg=gaps.min(), max_gap_deg=gaps.max(),
        tight_gap_excess=max(0.0, 90.0 - gaps.min()) / 30.0)
    line = {f"{name}_{q}": v for name, s in (("amb", amb), ("wake", wake)) for q, v in zip(LINE_STATE, s[1].T)}
    surge, yaw = np.abs(wake[2][:, 0]) * dx, np.abs(wake[2][:, 5]) * dyaw
    line |= dict(
        wmz_T_tot_mn=turned[1][:, 0], wmz_k_par_knm=turned[1][:, 4], delta_T_wake_mn=wake[1][:, 0] - amb[1][:, 0],
        delta_T_mz_mn=turned[1][:, 0] - wake[1][:, 0], delta_k_par_wake_knm=wake[1][:, 4] - amb[1][:, 4],
        delta_LBot_wake_m=wake[1][:, 8] - amb[1][:, 8])
    line |= {f"{name}_dT_{q}": v for name, s in (("amb", amb), ("wake", wake)) for q, v in zip(DOF_UNIT + ["dhnorm_knm"], s[2].T)}
    line |= dict(
        qs_dT_meander_surge_kn=surge, qs_dT_meander_yaw_kn=yaw, qs_dT_meander_tot_kn=np.hypot(surge, yaw),
        log10_qs_dT_meander_kn=np.log10(np.hypot(surge, yaw) + 1.0), qs_dT_proj_wake_kn=amb[2][:, [0, 1, 5]] @ poses["dtot"])
    return node, line


def statics(x, g, a):
    """Module 2 for all turbines."""
    rows = [statics_of(tuple(v), k, g, a) for k, v in enumerate(x[:, :12].tolist())]
    return tuple(single({k: np.array([r[i][k] for r in rows]) for k in rows[0][i]}) for i in (0, 1))


# Module 3: frequency-domain dynamics in the ambient and in the waked inflow

def waked_globals(g, a):
    """Global features (n, 12) with the wind speed and turbulence each turbine sees."""
    out = np.repeat(np.asarray(g, float)[None], len(a["u_eff_bg"]), 0)
    for k in np.flatnonzero(a["is_waked_any"]):
        u = max(a["u_eff_bg"][k], 3.2)
        out[k, [0, 3, 4, 5, 6, 7]] = [u, np.clip(a["ti_eff_gcl"][k], 0.01, 0.60), u ** 3, sigmoid(10.0 * (u - RATED)), ct(u), thrust_n(u)]
    return out


def dynamics_raft(raft, x, g, gw, a):
    """RAFT solutions of all turbines, ambient and waked."""
    shared = functools.lru_cache(None)(lambda mooring: raft(np.array(mooring), g))
    amb, wake = [shared(tuple(v)) for v in x[:, :12].tolist()], []
    for k in range(len(x)):
        meander = a["meander_Std_Fx_mn"][k], a["meander_Std_Mz_mnm"][k], a["f_meander_hz"][k]
        wake.append(raft(x[k, :12], gw[k], meander) if a["is_waked_any"][k] else amb[k])
    return tuple({k: np.array([r[k] for r in rows]) for k in rows[0]} for rows in (amb, wake))


def dynamics_fast(g, a, b, lb, known=None):
    """Estimate without RAFT from the static stiffness, the gust spread of the thrust and the wave height.

    `known`: optional RAFT results of the ambient inflow, three calibrated DELs and six motions per turbine."""
    n, hs, sigma = len(a["u_eff_bg"]), max(g[8], 0.05), a["sigma_T_lin_amb_mn"] * 1e3
    kx, ky = (np.maximum(b[f"amb_K_{q}_knm"], 5.0) for q in ("xx", "yy"))
    motion = np.array([np.clip(sigma / kx + 0.18 * hs, 0.05, 25.0), np.clip(0.35 * sigma / ky + 0.08 * hs, 0.02, 20.0),
                       np.full(n, np.clip(0.04 * hs, 0.005, 1.0)), np.full(n, np.clip(0.025 * hs, 0.005, 1.5)),
                       np.clip(0.25 * sigma / 1e3 + 0.08 * hs, 0.02, 3.0), np.full(n, np.clip(0.20 + 0.15 * hs, 0.05, 4.0))]).T
    if known is not None:
        motion = np.maximum(known[:, 3:], 1e-4)
    gust = np.clip((a["gh_T_std_eff_mn"] + 0.05) / (a["gh_T_std_amb_mn"] + 0.05), 0.35, 3.0)
    out = []
    for name, t, scale in (("amb", a["thrust_amb_mn"], np.ones(n)), ("wake", a["thrust_eff_bg_mn"], gust)):
        jac = np.stack([lb[f"{name}_dT_{q}"] for q in DOF_UNIT], -1)
        moved = motion * np.stack([scale, scale, np.ones(n), np.ones(n), scale, scale], -1)
        part = (jac * moved[:, None]) ** 2
        std = np.maximum(np.sqrt(part.sum(2)), 0.1)
        out.append(dict(
            t_mean=np.maximum(lb[f"{name}_T_tot_mn"] * 1e3, 1.0), t_std=std, motion=moved, tower=np.zeros((n, 3)), tower_phase=np.zeros((n, 3)),
            t_band=np.stack([np.sqrt(part[..., [0, 1, 5]].sum(2)), np.sqrt(part[..., [2, 3, 4]].sum(2)), 0.05 * std], 2),
            pose=np.array([b[f"mp_surge_{name}"], b[f"mp_sway_{name}"], -0.12 - 0.10 * t, 0 * t, 1.85 * t, b[f"mp_yaw_{name}"]]).T))
    amb, wake = out
    waves = np.hypot(lb["amb_chain_wave_inert_kn"], lb["amb_chain_wave_drag_kn"])
    rms = np.sqrt(((np.stack([lb[f"amb_dT_{q}"] for q in DOF_UNIT], -1) * motion[:, None]) ** 2).sum(2))
    amb["dl"] = np.maximum(2.2 * np.hypot(rms, 0.15 * waves), 0.1)
    if known is not None:
        dl = np.maximum(known[:, :3], 0.1) / calibrated(1.0, g[0])
        amb["dl"] = np.clip(dl ** (1.0 / RAFT["calibration"][3]), 0.05, 5000.0)
    wake["dl"] = np.maximum(amb["dl"] * np.clip(wake["t_std"] / amb["t_std"], 0.3, 3.0), 0.1)
    wake["t_std_meander"] = lb["qs_dT_meander_tot_kn"]
    wake["dl_meander"] = wake["dl"] * np.hypot(wake["t_std"], wake["t_std_meander"]) / np.maximum(wake["t_std"], 0.1)
    wake["motion_meander"] = np.array([b["qs_dx_meander_m"], *np.zeros((4, n)), b["qs_dyaw_meander_deg"]]).T
    return amb, wake


def dynamics(x, g, a, b, lb, raft=None):
    """Module 3: 52 platform and 49 line features, and the inputs of the single-turbine networks.

    `x` has 18 columns, or 27 with stored RAFT results of the ambient inflow for the estimate without RAFT."""
    gw = waked_globals(g, a)
    amb, wake = dynamics_raft(raft, x, g, gw, a) if raft else dynamics_fast(g, a, b, lb, x[:, 18:27] if x.shape[1] > 18 else None)
    both, line, peak = {}, {}, {}
    for name, s, ws in (("amb", amb, g[0]), ("wake", wake, gw[:, :1])):
        low, wave, high = np.moveaxis(s["t_band"], 2, 0)
        mean, share = np.maximum(s["t_mean"], 10.0), s["t_band"] ** 2 / np.maximum((s["t_band"] ** 2).sum(2, keepdims=True), 1e-9)
        capped = np.sqrt((low * np.minimum(1.0, 0.35 * mean / np.maximum(low, 1e-3))) ** 2 + wave ** 2 + high ** 2)
        dl, phase = calibrated(s["dl"], ws), np.radians(s["tower_phase"])
        cap = dl * capped / np.maximum(np.sqrt(np.maximum((s["t_band"] ** 2).sum(2), 1e-6)), 1e-3)
        s |= dict(cal=dl, cap=cap)
        both |= {f"raft_pose_{name}_{q}": v for q, v in zip(DOF, s["pose"].T)} | {f"raft_std_{name}_{q}": v for q, v in zip(DOF, s["motion"].T)}
        peak[name] = 1.0 / (1.0 + np.exp(-np.clip((s["motion"][:, 0] - 6.0) / 1.5, -30.0, 30.0))), (low / mean).max(1)
        values = dict(
            del_raw_kn=s["dl"], del_cal_kn=dl, log10_del_cal=log10(dl), t_mean_kn=s["t_mean"], t_std_kn=s["t_std"], t_band_lf_kn=low,
            t_band_wave_kn=wave, t_band_hf_kn=high, bfrac_lf=share[..., 0], bfrac_wave=share[..., 1], bfrac_hf=share[..., 2],
            h_tower_mnm=s["tower"], cos_h_tower=np.cos(phase), sin_h_tower=np.sin(phase), lf_over_tmean=low / mean,
            log10_lf_over_wave=np.log10((low + 0.5) / (wave + 0.5)), del_capped_cal_kn=cap, log10_del_capped_cal=log10(cap))
        line |= {f"raft_{name}_{k}": v for k, v in values.items()}
    motion = np.hypot(wake["motion"], wake["motion_meander"])
    for name, v in (("dpose_wake", wake["pose"] - amb["pose"]), ("dstd_wake", wake["motion"] - amb["motion"]),
                    ("std_meander_fd", wake["motion_meander"]), ("std_maug", motion)):
        both |= {f"raft_{name}_{q}": c for q, c in zip(DOF, v.T)}
    node = both | {f"raft_{q}_{name}": peak[name][i] for i, q in enumerate(("surge_res_flag", "max_lf_over_tmean")) for name in ("amb", "wake")}
    maug = calibrated(wake["dl_meander"], gw[:, :1])
    line |= dict(raft_delta_del_cal_kn=wake["cal"] - amb["cal"], raft_log10_ratio_del_cal=log10(wake["cal"]) - log10(amb["cal"]))
    line |= {f"raft_delta_{q}_kn": line[f"raft_wake_{q}_kn"] - line[f"raft_amb_{q}_kn"] for q in ("t_mean", "t_std", "t_band_lf", "t_band_wave", "t_band_hf")}
    line |= dict(
        raft_maug_del_raw_kn=wake["dl_meander"], raft_maug_del_cal_kn=maug, raft_maug_log10_del_cal=log10(maug),
        raft_maug_log10_ratio_over_amb=log10(maug) - log10(amb["cal"]), raft_meander_fd_t_std_kn=wake["t_std_meander"],
        raft_log10_meander_fd_t_std=np.log10(wake["t_std_meander"] + 1.0))
    base = np.c_[np.asarray(x, float)[:, :12], lb["wake_T_tot_mn"], b["mp_surge_wake"], b["mp_sway_wake"], b["mp_yaw_wake"]]
    limited = np.c_[np.minimum(wake["motion"][:, 0], 6.0), wake["motion"][:, 1:]]
    routed = dict(wake=np.c_[base, wake["cal"], wake["motion"]], cap=np.c_[base, wake["cap"], limited], maug=np.c_[base, maug, motion], g=gw)
    return single(node), single(line), single(routed)


# Module 4: features of each line relative to its neighbours and the platform motion

def line_features(x, a, b, lb, c, lc):
    """43 line features."""
    p = chain(x)
    h, deg = p["angle"], (90.0 - x[:, [0, 4, 8]]) % 360.0
    other = [np.roll(deg, -1, 1), np.roll(deg, -2, 1)]
    ccw, cw = (np.minimum(*((s * (o - deg)) % 360.0 for o in other)) for s in (1, -1))
    cos, sin = np.cos(h), np.sin(h)
    damage = log10((lc["raft_wake_del_capped_cal_kn"] * 1e-3 / np.maximum(p["area"], 1e-6)) ** 3, 1e-9)

    def share(v, by, floor):
        return v / np.maximum(by(v, axis=1, keepdims=True), floor)

    def along(name):
        return -(b[f"mp_{name[0]}surge_{name[1]}"][:, None] * cos + b[f"mp_{name[0]}sway_{name[1]}"][:, None] * sin)
    amb, wake = along(("", "amb")), along(("", "wake"))
    size = [np.maximum(np.hypot(b[f"mp_surge_{q}"], b[f"mp_sway_{q}"]), 1e-3)[:, None] for q in ("amb", "wake")]
    jac = np.stack([lb[f"wake_dT_{q}"] for q in DOF_UNIT], -1)
    rms = np.sqrt(((jac * np.stack([c[f"raft_std_wake_{q}"] for q in DOF], -1)[:, None]) ** 2).sum(2))
    turn = np.degrees(a["mz_wake_frozen_mnm"] / np.maximum(b["wake_K_yaw_mnmrad"], 1.0))
    return single(dict(
        sin_h_math=sin, cos_h_math=cos, cos_2h_math=np.cos(2 * h), sin_2h_math=np.sin(2 * h), cos_3h_math=np.cos(3 * h), sin_3h_math=np.sin(3 * h),
        d_nom_m=p["nominal"], diam_m=p["d"], A_chain_m2=p["area"], m_per_m_kg=p["mass"], EA_GN=p["stiffness"] / 1e9, anchor_rad_m=p["radius"],
        line_len_m=p["length"], L_over_R=p["length"] / np.maximum(p["radius"], 1.0), L_excess_over_diag_m=p["length"] - np.hypot(p["radius"] - ARM, DROP),
        gap_ccw_deg=ccw, gap_cw_deg=cw, min_neighbor_gap_deg=np.minimum(ccw, cw), sector_share=0.5 * (ccw + cw) / 120.0, gap_asymmetry=(ccw - cw) / 120.0,
        rel_diam=share(p["d"], np.mean, 1e-6), rel_rad=share(p["radius"], np.mean, 1.0), rel_len=share(p["length"], np.mean, 1.0),
        share_T_amb=share(lb["amb_T_tot_mn"], np.sum, 1e-4), share_T_wake=share(lb["wake_T_tot_mn"], np.sum, 1e-4),
        norm_max_T_wake=share(lb["wake_T_tot_mn"], np.max, 1e-4), share_kpar_wake=share(lb["wake_k_par_knm"], np.sum, 1e-3),
        norm_max_kpar_wake=share(lb["wake_k_par_knm"], np.max, 1e-3), norm_max_del_cal_amb=share(lc["raft_amb_del_cal_kn"], np.max, 1e-3),
        norm_max_del_cal_wake=share(lc["raft_wake_del_cal_kn"], np.max, 1e-3), norm_max_del_cap_wake=share(lc["raft_wake_del_capped_cal_kn"], np.max, 1e-3),
        log10_stress_dmg_cap_wake=damage, rel_stress_dmg_to_crit=damage - damage.max(1, keepdims=True),
        proj_disp_amb_m=amb, proj_disp_wake_m=wake, proj_delta_disp_wake_m=along(("d", "wake")), cos_disp_amb=amb / size[0], cos_disp_wake=wake / size[1],
        wake_shear_line_align=a["disk_u_lr_bg"][:, None] * sin, wake_cross_line_align=a["signed_cross_weighted_D"][:, None] * sin,
        yaw_torque_tension_shift_kn=lb["wake_dT_dyaw_kndeg"] * turn[:, None], lin_rms_raft_wake_kn=rms, log10_lin_rms_raft_wake_kn=np.log10(rms + 1.0)))


# Module 5: wakes after the platforms have drifted, vertical shear, motion of the upstream rotors

def relocation(pos, x, g, link, a, ea, b, c):
    """38 features per turbine and 12 per edge."""
    n, ws, ti, (src, dst) = len(pos), g[0], g[3], link
    ambient, wake = np.asarray(x, float)[:, 15:18], np.c_[b["mp_surge_wake"], b["mp_sway_wake"], b["mp_yaw_wake"]]
    turned, raft = np.c_[b["mp_surge_wmz"], b["mp_sway_wmz"]], np.stack([c[f"raft_pose_wake_{q}"] for q in ("surge", "sway", "yaw")], -1)
    nominal = pos - ambient[:, :2]
    moved = nominal + raft[:, :2]
    model = wakes.models()["bg"]
    (_, u0, t0), (_, u1, _), (sim2, u2, t2) = (wakes.solve(model, p, ws, ti) for p in (nominal, nominal + turned, moved))
    u, t, thrust, mz = (a[k] for k in ("u_eff_bg", "ti_eff_gcl", "thrust_eff_bg_mn", "mz_wake_frozen_mnm"))
    waked, mz2 = np.flatnonzero(np.bincount(dst, None, n)), np.zeros(n)
    free = wakes.disk_moments(ws * ((HUB + DZ) / HUB)[None] ** CFG["farm"]["shear_exponent"], np.array([ws]))
    shear = {k: np.full(n, free[k][0]) for k in ("tb", "std", "range", "my")}
    if len(waked):
        sheared = wakes.solve(wakes.models(shear=True)["bg"], pos, ws, ti)[0]
        d = wakes.disk(sheared, pos[waked], u[waked])
        for k in shear:
            shear[k][waked] = d[k]
        mz2[waked] = wakes.disk(sim2, moved[waked], u2[waked])["mz"]

    # Edges at the nominal and the drifted positions
    down, cross, ov, width = ea["downstream_D"], ea["crosswind_D"], ea["overlap_niay"], np.maximum(ea["sigma_niay_D"], 1e-3)
    (d0, c0, o0), (d2, c2, o2) = ((*((p[dst] - p[src]) / D).T, None) for p in (nominal, moved))
    o0, o2 = (np.where(q > 0, np.exp(-0.5 * (s / width) ** 2), 0.0) for q, s in ((d0, c0), (d2, c2)))
    edge = dict(nom_down_D=d0, nom_cross_D=c0, nom_overlap_niay=o0, delta_down_reloc_D=down - d0, delta_cross_reloc_D=cross - c0,
                delta_abs_cross_reloc_D=np.abs(cross) - np.abs(c0), delta_ov_reloc=ov - o0, fp2_down_D=d2, fp2_cross_D=c2,
                delta_cross_fp2_D=c2 - cross, fp2_overlap_niay=o2, delta_ov_fp2=o2 - ov)

    # Motion of the upstream rotors, weighted with the wake overlap
    weight = np.bincount(dst, ov + 1e-6, n)

    def upstream(v):
        return np.bincount(dst, (ov + 1e-6) * v[src], n) / np.where(weight > 0, weight, 1.0)
    surge, sway = (np.minimum(c[f"raft_std_wake_{q}"], 10.0) for q in ("surge", "sway"))
    src_sway, sig = upstream(sway), a["sigma_y_meander_m"]
    spread = np.where(weight > 0, np.hypot(sig, src_sway), 0.0)
    speed = [upstream(s * 2.0 * math.pi / np.maximum(b[f"wake_T_{q}_s"], 20.0)) for s, q in ((surge, "surge"), (sway, "sway"))]
    node = dict(reloc_amb_mag_m=np.hypot(*ambient[:, :2].T), reloc_raft_mag_m=np.hypot(*raft[:, :2].T))
    for name, ref in (("raft_wake_minus_mp_amb", ambient), ("raft_minus_mp_wake", wake)):
        node |= {f"{name}_{q}": v for q, v in zip(("surge_m", "sway_m", "yaw_deg"), (raft - ref).T)}
    node |= dict(
        fp2_mp_shift_mag_m=np.hypot(*(turned - ambient[:, :2]).T), fp2_raft_shift_mag_m=np.hypot(*(raft - ambient)[:, :2].T),
        u_eff_nom=u0, delta_u_reloc_benefit=u - u0, u_eff_fp2_mp=u1, delta_u_fp2_mp=u1 - u, u_eff_fp2_raft=u2, delta_u_fp2_raft=u2 - u,
        ti_eff_nom=t0, delta_ti_reloc_benefit=t - t0, ti_eff_fp2_raft=t2, delta_ti_fp2_raft=t2 - t, thrust_fp2_raft_mn=wakes.thrust(u2),
        delta_thrust_fp2_raft_mn=wakes.thrust(u2) - thrust, mz_wake_fp2_raft_mnm=mz2, delta_mz_fp2_raft_mnm=mz2 - mz,
        shear_u_top_minus_bot_ms=shear["tb"], shear_u_disk_std_ms=shear["std"], shear_u_disk_range_ms=shear["range"], shear_my_tilt_mnm=shear["my"],
        shear_my_tilt_amb_mnm=np.full(n, free["my"][0]), shear_delta_my_tilt_mnm=shear["my"] - free["my"][0], src_std_sway_w_m=src_sway,
        src_std_surge_w_m=upstream(surge), src_std_pitch_w_deg=upstream(c["raft_std_wake_pitch"]), src_std_yaw_w_deg=upstream(c["raft_std_wake_yaw"]),
        sigma_y_meander_float_m=spread, float_meander_amp_ratio=np.where(sig > 1e-3, spread / np.maximum(sig, 1e-3), 1.0),
        src_surge_vel_proxy_ms=speed[0], src_sway_vel_proxy_ms=speed[1])
    return single(node), single(edge)


# Module 6a: lateral drift from yaw, fairlead height, slack gates

def coupling(x, g, a, b, lb, c, yaw20, yaw19):
    """31 platform and 16 line features; yaw20 and yaw19 are the yaw predictions of the two single-turbine networks."""
    ws, ti, hs, tp, n = g[0], g[3], g[8], max(g[9], 1.0), len(x)
    thrust, mz_yaw = a["thrust_eff_bg_mn"] * 1e3, b["mp_dyaw_mz"]
    kx, ky, kr = (np.maximum(b[f"wake_K_{q}"], 1.0) for q in ("xx_knm", "yy_knm", "yaw_mnmrad"))
    kxy = b["wake_K_xy_knm"]
    det = np.maximum(kx * ky - kxy ** 2, 1.0)
    cx, cy, cxy = ky / det, kx / det, -kxy / det
    pose = {q: c[f"raft_pose_wake_{q}"] for q in DOF}

    def side(yaw):
        return thrust * np.sin(np.radians(yaw))
    f_raft, f_mz, drop = side(pose["yaw"]), side(mz_yaw), thrust * (np.cos(np.radians(pose["yaw"])) - 1.0)
    f20, f20_mz, f19_mz = side(yaw20 - pose["yaw"]), side(yaw20 + mz_yaw - pose["yaw"]), side(yaw19 + mz_yaw - pose["yaw"])
    steep = hs / tp ** 2 * ws * ti
    node = dict(
        inv_K_xx_m_per_kn=1.0 / kx, inv_K_yy_m_per_kn=1.0 / ky, inv_K_yaw_rad_per_mnm=1.0 / kr, C_xx_2d_m_per_kn=cx, C_yy_2d_m_per_kn=cy,
        C_xy_2d_m_per_kn=cxy, log10_K_yy_knm=np.log10(ky), T_eff_over_K_yy_m=thrust / ky, T_eff_C_yy_2d_m=thrust * cy, Fy_ff_raft_kn=f_raft,
        Fy_ff_mz_kn=f_mz, Fy_ff_zs_d20b_kn=side(yaw20), dsway_ff_raft_1d_m=f_raft / ky, dsway_ff_raft_2d_m=cxy * drop + cy * f_raft,
        dsurge_ff_raft_2d_m=cx * drop + cxy * f_raft, dsway_ff_mz_1d_m=f_mz / ky, dsway_ff_mz_2d_m=cy * f_mz, dsurge_ff_mz_2d_m=cxy * f_mz,
        dsway_ff_zs_d20b_abs_1d_m=side(yaw20) / ky, dsway_ff_zs_d19b_abs_1d_m=side(yaw19) / ky, dsway_ff_zs_d20b_1d_m=f20 / ky,
        dsway_ff_zs_d20b_2d_m=cy * f20, dsway_ff_zs_d20b_mz_2d_m=cy * f20_mz, dsurge_ff_zs_d20b_mz_2d_m=cxy * f20_mz,
        dsway_ff_zs_d19b_mz_2d_m=cy * f19_mz, dsway_ff_mz_hardened_m=10.0 * np.arcsinh(cy * f_mz / 10.0),
        dsway_ff_zs_mz_hardened_m=10.0 * np.arcsinh(cy * f20_mz / 10.0), towSS_steep_wind_ti=np.full(n, steep), towSS_steep_stiff=steep * ky / 100.0,
        ws_below_9_gap_ms=np.full(n, max(0.0, 9.0 - ws)), u_eff_below_9_gap_ms=np.maximum(0.0, 9.0 - a["u_eff_bg"]))
    p = chain(x)
    cos, sin = np.cos(p["angle"]), np.sin(p["angle"])

    def arm(deg):
        return ARM * np.sin(np.radians(deg))[:, None]

    def height(name):
        r = {q: c[f"raft_pose_{name}_{q}"] for q in ("heave", "roll", "pitch")}
        s = {q: c[f"raft_std_{name}_{q}"] for q in ("heave", "roll", "pitch")}
        return (DROP + r["heave"][:, None] - arm(r["pitch"]) * cos + arm(r["roll"]) * sin, -arm(r["pitch"]) * cos,
                np.sqrt(s["heave"][:, None] ** 2 + (arm(s["pitch"]) * cos) ** 2 + (arm(s["roll"]) * sin) ** 2))
    (h_wake, tilt, z_wake), (h_amb, _, z_amb) = height("wake"), height("amb")
    std = {q: c[f"raft_std_wake_{q}"][:, None] for q in ("surge", "sway")}
    jac = np.stack([lb[f"wake_dT_{q}"] for q in DOF_UNIT], -1)
    offset = np.stack([pose["surge"] - b["mp_surge_wake"], pose["sway"] - b["mp_sway_wake"], pose["heave"], pose["roll"], pose["pitch"],
                       pose["yaw"] - b["mp_yaw_wake"]], -1)
    follow = np.stack([cxy * f20_mz, cy * f20_mz, yaw20 + mz_yaw - pose["yaw"]], -1)
    raft = -(pose["surge"][:, None] * cos + pose["sway"][:, None] * sin)
    gate = sigmoid((lb["wake_decl_deg"] - 80.0) / 3.0) * sigmoid((5.0 - lb["wake_k_par_knm"]) / 1.5)
    line = dict(
        H_fair_wake_m=h_wake, H_fair_amb_m=h_amb, delta_H_fair_wake_m=h_wake - h_amb, z_fair_pitch_arm_m=tilt, z_fair_std_wake_m=z_wake,
        z_fair_std_amb_m=z_amb, r_fair_hor_std_wake_m=np.hypot(std["surge"] * cos, std["sway"] * sin),
        t_fair_hor_std_wake_m=np.sqrt((std["surge"] * sin) ** 2 + (std["sway"] * cos) ** 2 + arm(c["raft_std_wake_yaw"]) ** 2),
        raft_proj_disp_wake_m=raft, delta_proj_raft_minus_mp_m=raft + (b["mp_surge_wake"][:, None] * cos + b["mp_sway_wake"][:, None] * sin),
        delta_T_raft_minus_mp_kn=(jac * offset[:, None]).sum(2), delta_T_ff_zs_mz_kn=(jac[..., [0, 1, 5]] * follow[:, None]).sum(2),
        vert_slack_gate=gate, semi_slack_gate=(1.0 - gate) * sigmoid((10.0 - lb["wake_k_par_knm"]) / 2.5), f_weight_zstd_kn=p["weight"] * z_wake / 1e3,
        catenary_susp_ratio=lb["wake_L_susp_m"] / np.maximum(h_wake, 1.0))
    return single(node), single(line)
