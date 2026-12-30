"""Features of a farm, predictions of the single-turbine networks and input tensors of the farm network."""
import functools

import numpy as np
import torch
from wemlp.mooring import M
from wemlp.predict import Ensemble

from . import CFG, physics, wakes
from .wakes import sigmoid

# Columns of the network inputs; the global features are wind speed, turbulence intensity, Ct, thrust, Hs and Tp
GLOBAL = [0, 3, 6, 7, 8, 9]
AERO = """u_eff_bg u_eff_niay u_eff_turbo delta_u_bg u_ratio_bg ti_eff_gcl ti_eff_ch ti_eff_stf delta_ti_gcl meander_TI_eff sigma_u_amb
    sigma_u_eff_gcl thrust_eff_bg_mn dT_dU_eff_mn_per_ms gh_T_std_eff_mn gh_P_std_eff_mw abs_dist_rated_eff crossed_rated_flag disk_u_min_bg
    disk_u_lr_niay mz_wake_frozen_mnm max_overlap_ti sum_single_du_frac wake_K_xx_knm wake_K_yy_knm wave_steepness wave_power_proxy
    wind_wave_ratio delta_hs_median delta_tp_median Tp_over_Tsurge Tp_over_Tsway shear_u_disk_std_ms shear_u_disk_range_ms shear_my_tilt_mnm
    delta_u_fp2_raft fp2_raft_shift_mag_m towSS_steep_wind_ti towSS_steep_stiff ws_below_9_gap_ms u_eff_below_9_gap_ms""".split()
POSITION = """u_eff_bg u_eff_niay delta_u_bg ti_eff_gcl thrust_eff_bg_mn delta_thrust_bg_mn disk_u_lr_niay disk_u_lr_norm mz_wake_frozen_mnm
    dU_eff_dy_ms_per_D max_overlap_ti sum_overlap_ti sum_single_du_frac mp_surge_wmz mp_sway_wmz mp_yaw_wmz mp_dsurge_tot mp_dsway_tot
    mp_dsway_mz mp_dyaw_mz mp_dyaw_tot wake_K_xx_knm wake_K_yy_knm wake_K_xy_knm wake_K_yaw_mnmrad wake_K_yyaw_mnrad wake_K_h_aniso
    wake_T_surge_s wake_T_sway_s wave_power_proxy wind_wave_ratio raft_pose_amb_yaw raft_pose_wake_surge raft_pose_wake_sway
    raft_pose_wake_heave raft_pose_wake_roll raft_pose_wake_pitch raft_pose_wake_yaw raft_wake_minus_mp_amb_surge_m
    raft_wake_minus_mp_amb_sway_m raft_minus_mp_wake_surge_m raft_minus_mp_wake_sway_m raft_minus_mp_wake_yaw_deg fp2_raft_shift_mag_m
    delta_u_fp2_raft inv_K_xx_m_per_kn inv_K_yy_m_per_kn inv_K_yaw_rad_per_mnm C_xx_2d_m_per_kn C_yy_2d_m_per_kn C_xy_2d_m_per_kn
    log10_K_yy_knm T_eff_over_K_yy_m T_eff_C_yy_2d_m Fy_ff_raft_kn Fy_ff_mz_kn Fy_ff_zs_d20b_kn dsway_ff_raft_1d_m dsway_ff_raft_2d_m
    dsurge_ff_raft_2d_m dsway_ff_mz_1d_m dsway_ff_mz_2d_m dsurge_ff_mz_2d_m dsway_ff_zs_d20b_abs_1d_m dsway_ff_zs_d19b_abs_1d_m
    dsway_ff_zs_d20b_1d_m dsway_ff_zs_d20b_2d_m dsway_ff_zs_d20b_mz_2d_m dsurge_ff_zs_d20b_mz_2d_m dsway_ff_zs_d19b_mz_2d_m
    dsway_ff_mz_hardened_m dsway_ff_zs_mz_hardened_m""".split()
WAKE = """u_eff_bg delta_u_bg ti_eff_gcl delta_ti_gcl thrust_eff_bg_mn delta_thrust_bg_mn disk_u_lr_niay mz_wake_frozen_mnm sigma_y_meander_D
    max_overlap_ti sum_overlap_ti sum_single_du_frac fp2_raft_shift_mag_m delta_u_fp2_raft sigma_y_meander_float_m src_std_sway_w_m""".split()
EDGE = """distance_D downstream_D crosswind_D abs_crosswind_D angle_rad inv_downstream_D sigma_niay_D cross_over_sigma_niay overlap_bg
    overlap_niay circle_overlap_niay half_disk_asym_niay shear_deriv_niay curv_deriv2_niay du_edge_bg_frac ti_add_edge_gcl ct_src tau_adv_s
    delta_cross_reloc_D delta_ov_reloc fp2_cross_D delta_ov_fp2""".split()
LINE = """sin_h_math cos_h_math diam_m m_per_m_kg anchor_rad_m line_len_m L_over_R L_excess_over_diag_m min_neighbor_gap_deg share_T_wake
    proj_disp_wake_m proj_delta_disp_wake_m amb_decl_deg amb_LBot_m amb_dT_dz_knm amb_dT_dpitch_kndeg wake_T_tot_mn wake_T_hor_mn
    wake_decl_deg wake_k_par_knm wake_k_perp_knm wake_k_par_over_eal wake_LBot_m wake_L_susp_m wake_frac_grounded wake_stress_mpa
    wake_chain_heave_weight_kn wake_slack_heavy_idx raft_wake_t_mean_kn raft_wake_t_std_kn raft_wake_t_band_lf_kn raft_wake_t_band_wave_kn
    raft_wake_t_band_hf_kn raft_wake_bfrac_lf raft_wake_bfrac_wave raft_wake_h_tower_mnm raft_wake_lf_over_tmean
    raft_maug_log10_del_cal""".split()
SLACK = """diam_m m_per_m_kg line_len_m L_over_R wake_decl_deg wake_k_par_knm wake_LBot_m wake_L_susp_m wake_frac_grounded
    wake_chain_heave_weight_kn wake_slack_heavy_idx raft_wake_t_std_kn raft_wake_h_tower_mnm""".split()
POSE = ["raft_pose_wake_surge", "raft_pose_wake_sway", "raft_pose_wake_yaw"]


@functools.lru_cache
def ensemble(name):
    return Ensemble(name)


def single_turbine(x, g, amb, routed):
    """Mean and standard deviation of the two network ensembles for the ambient and the waked inflow."""
    g = np.broadcast_to(g, (len(x), 12))
    amb = x[:, :27] if x.shape[1] > 18 else np.c_[x, amb]
    jobs = dict(d19_amb=(amb, g), d19_wake=(routed["wake"], routed["g"]), d20_amb=(amb, g), d20_wake=(routed["wake"], routed["g"]),
                d20_cap=(routed["cap"], routed["g"]), d20_maug=(routed["maug"], routed["g"]))
    out = {}
    for name, (features, inflow) in jobs.items():
        small = name.startswith("d19")
        p = ensemble("d19b_stern" if small else "d20b_stern").members(features[:, :18] if small else features, inflow)
        out[name], out[name + "_std"] = (v.astype(np.float32).astype(float) for v in (p.mean(0), p.std(0)))
    return out


@functools.lru_cache
def raft_model(use=True):
    """RAFT model of one turbine or None; every process keeps one."""
    if use:
        from wemlp.raft import Turbine
        return Turbine()


def features(pos, g, x, raft=None):
    """All features of a farm in the wind frame (wind along +x).

    pos: positions [m], in the simulated farms with the static offset of the platforms, g: 12 global features, x: 12 mooring
    features, 18 with the static state in the ambient wind or 27 with stored RAFT results for it, raft: `raft_model()`, or None for
    the fast estimate of the dynamics."""
    pos, g, x = (np.asarray(v, float) for v in (pos, g, x))
    link, attr = wakes.edges(pos)
    a, ea = wakes.features(pos, g, link, attr)
    b, lb = physics.statics(x, g, a)
    if x.shape[1] == 12:
        x = np.c_[x, lb["amb_T_tot_mn"], b["mp_surge_amb"], b["mp_sway_amb"], b["mp_yaw_amb"]]
    c, lc, routed = physics.dynamics(x, g, a, b, lb, raft)
    ld = physics.line_features(x, a, b, lb, c, lc)
    e, ee = physics.relocation(pos, x, g, link, a, ea, b, c)
    x, g = (np.float32(v).astype(float) for v in (x, g))            # precision of the training data
    known = np.c_[lc["raft_amb_del_cal_kn"], np.stack([c[f"raft_std_amb_{q}"] for q in physics.DOF], 1)]
    prior = single_turbine(x, g, known, routed)
    f, lf = physics.coupling(x, g, a, b, lb, c, prior["d20_wake"][:, 11], prior["d19_wake"][:, 11])
    return dict(pos=pos, x=x, g=np.repeat(g[None], len(x), 0), farm=np.zeros(len(x), int), link=link, node=a | b | c | e | f,
                static=lb, dynamic=lc, line=ld, coupled=lf, edge=ea | ee, prior=prior, capped=routed["cap"][:, 18:21])


def join(farms):
    """One feature set for several farms; `farm` numbers the farm of each turbine."""
    first = farms[0]
    start = np.cumsum([0] + [len(f["x"]) for f in farms])
    out = {k: np.concatenate([f[k] for f in farms]) for k in ("pos", "x", "g", "capped")}
    out |= {k: {q: np.concatenate([f[k][q] for f in farms]) for q in v} for k, v in first.items() if isinstance(v, dict)}
    out["link"] = np.concatenate([f["link"] + s for f, s in zip(farms, start)], 1)
    out["farm"] = np.repeat(np.arange(len(farms)), np.diff(start))
    return out


def take(f, turbines):
    """Features of selected turbines, for models that do not use the edges."""
    return {k: {q: v[turbines] for q, v in d.items()} if isinstance(d, dict) else d[turbines] for k, d in f.items() if k not in ("link", "edge")}


def is_slack(f):
    """Lines that hang almost vertically with little stiffness, (n, 3)."""
    return (f["static"]["wake_decl_deg"] >= CFG["slack"]["declination"]) & (f["static"]["wake_k_par_knm"] < CFG["slack"]["stiffness"])


def tensors(f, message_passing=False):
    """Input tensors of the farm network (before standardization)."""
    node, p, x, g = f["node"], f["prior"], f["x"], f["g"]
    line = f["line"] | f["static"] | f["dynamic"]
    n, s = len(x), CFG["slack"]

    def pick(d, names):
        return np.stack([d[k] for k in names], -1)

    def positive(v, floor=0.5):
        return np.maximum(v, floor)
    pose, turned = pick(node, POSE), pick(node, ["mp_surge_wmz", "mp_sway_wmz", "mp_yaw_wmz"])
    d19, d20, a19, a20 = p["d19_wake"], p["d20_cap"], p["d19_amb"], p["d20_amb"]
    t19, t20, t_maug, t_raft = (positive(v) for v in (d19[:, 6:9], d20[:, 6:9], p["d20_maug"][:, 6:9], f["capped"]))
    mid = np.sqrt(t19 * t20)
    chain = 10.0 ** np.clip(line["amb_log10_chain_wave_dyn_kn"], -2.0, 3.0)
    gate = sigmoid((line["wake_decl_deg"] - 80.0) / 2.0) * sigmoid((5.0 - line["wake_k_par_knm"]) / 1.5)
    size = (x[:, [1, 5, 9]] / M["diameter_factor"]) ** 2
    heavy = gate * sigmoid((x[:, [1, 5, 9]] - 0.25) / 0.02)
    larger, same = ((op(mid[:, None], mid[:, :, None])).sum(-1) for op in (np.greater, np.equal))
    own = np.stack([
        np.log(t19), np.log(t20), np.log(t_maug), np.log(t_raft), np.log(mid), np.log(t20) - np.log(t19), np.log(t_maug) - np.log(t20),
        np.log(t19) - np.log(positive(a19[:, 6:9])), np.log(t20) - np.log(positive(a20[:, 6:9])), p["d19_wake_std"][:, 6:9] / t19,
        p["d20_cap_std"][:, 6:9] / t20, np.log(chain), line["raft_wake_h_tower_mnm"] * size * node["raft_std_wake_heave"][:, None],
        size * g[:, 8:9] * g[:, :1], gate, heavy, heavy * chain, np.log(chain) - np.log(mid), (larger + 0.5 * (same - 1.0)) / 2.0,
        mid / mid.sum(1, keepdims=True)], -1)
    coupled = np.stack(list(f["coupled"].values()), -1)
    out = dict(
        x_aero=np.c_[g[:, GLOBAL], pick(node, AERO), d19[:, :6], d20[:, :6], d20[:, :6] - a20[:, :6], d19[:, :6] - a19[:, :6],
                     p["d19_wake_std"][:, :6], p["d20_cap_std"][:, :6]],
        x_pos=np.c_[g[:, GLOBAL], pick(node, POSITION), d19[:, 9:], d20[:, 9:], d20[:, 9:] - pose, d19[:, 9:] - pose, d20[:, 9:] - turned],
        x_wake=np.c_[g[:, GLOBAL], pick(node, WAKE)], x_fline=np.concatenate([pick(line, LINE), own, coupled], -1),
        x_vs=np.concatenate([pick(line, SLACK), own[..., [0, 1, 4, 11, 12, 13, 14, 15]], coupled,
                             np.broadcast_to(g[:, None, [0, 3, 8, 9]], (n, 3, 4))], -1),
        edge_AE_norm=pick(f["edge"], EDGE) if message_passing else np.zeros((0, len(EDGE))))
    out = {k: np.sign(v) * np.log1p(np.abs(v)) for k, v in out.items()}
    k = np.stack([pick(node, ["wake_K_xx_knm", "wake_K_xy_knm"]), pick(node, ["wake_K_xy_knm", "wake_K_yy_knm"])], 1)
    value, vector = np.linalg.eigh(k)
    angle = np.arctan2(g[:, 1:2], g[:, 2:3]) - np.radians(x[:, [0, 4, 8]])
    out |= dict(
        direction=np.stack([np.cos(angle), np.sin(angle)], -1),
        strength=np.abs(pick(node, ["max_overlap_ti", "sum_single_du_frac", "delta_ti_gcl"])),
        jacobian=pick(line, ["wake_dT_dx_knm", "wake_dT_dy_knm", "wake_dT_dyaw_kndeg"]),
        anchors=np.log(np.stack([t19, t20, t_maug, t_raft, positive(chain)], -1)), power=0.5 * (d19[:, 0] + d20[:, 0]),
        structure=np.sqrt(positive(d19[:, 1:6], 10.0) * positive(d20[:, 1:6], 10.0)), yaw=0.5 * (d19[:, 11] + d20[:, 11]), pose=pose,
        compliance=vector / np.maximum(value, s["min_stiffness"])[:, None] @ vector.transpose(0, 2, 1),
        thrust=node["thrust_eff_bg_mn"][:, None] * 1e3, gate=gate, diameter=x[:, [1, 5, 9]])
    out = {k: torch.tensor(v, dtype=torch.float32) for k, v in out.items()}
    link = f["link"] if message_passing else np.zeros((2, 0), int)
    return out | dict(link=torch.tensor(link), farm=torch.tensor(f["farm"]))
