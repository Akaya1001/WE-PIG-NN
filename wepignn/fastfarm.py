"""FAST.Farm v3.4.1 input files of a farm run and the order in which TurbSim and FAST.Farm use them."""
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
from wemlp import openfast
from wemlp.mooring import equilibrium, geometry, lines, moordyn_file, segments, state
from wemlp.turbine import thrust

from . import CFG
from .campaign import D, moorings, rotated

F, HUB, SHEAR = CFG["fastfarm"], CFG["farm"]["hub_height"], CFG["farm"]["shear_exponent"]
LOW, HIGH, BOTTOM, DT = F["low_box"], F["high_box"], F["bottom"], F["time_step"]


def wind_frame(c):
    """Mooring lines of all turbines in the wind frame, relative to the platforms at rest under thrust, and the 18 mooring features."""
    x, moored = [], []
    for design in c["mooring"]:
        rows = lines(design)
        for r in rows:
            for end in ("anchor", "fairlead"):
                r[end] = tuple(f"{v:.2f}" for v in rotated([map(float, r[end])], c["wd"])[0])
        with moordyn_file(rows) as path:
            x.append([*geometry(rows).tolist(), *state(equilibrium(path, (thrust(c["ws"]), 0.0), ((1, False), (1, True), (4, False))))])
        moored.append([r | dict(anchor=tuple(f"{float(a) - o:.2f}" for a, o in zip(r["anchor"], x[-1][15:17]))) for r in rows])
    return moored, x


def points(length, spacing):
    n = math.ceil(length / spacing) + 1
    return n + (n % 2 == 0)


def boxes(c, pos):
    """Grids and time steps of the large box and of the boxes at the turbines, and the turbine positions in the frame of the boxes."""
    x, y = rotated(c["box"], c["wd"]).T
    low, high = y.min() - (1 + LOW["side"]) * D, y.max() + (1 + LOW["side"]) * D
    extent = HIGH["wide" if c["wide"] else "narrow"]
    dt = round(DT * max(1, min(int(F["meander_constant"] * D / (10 * c["ws"]) / DT + 1e-9), F["max_steps"])), 2)
    b = dict(dt=dt, ny=points(high - low, LOW["spacing"]), nz=points(LOW["height"] * D + HUB, LOW["spacing"]),
             ny_high=points(extent * D, HIGH["spacing"]), nz_high=points(HUB + HIGH["height"] * D, HIGH["spacing"]))
    mid = [c["ws"] * ((BOTTOM + s * (n // 2)) / HUB) ** SHEAR for s, n in ((LOW["spacing"], b["nz"]), (HIGH["spacing"], b["nz_high"]))]
    fine = round(HIGH["spacing"] / (mid[1] * DT)) * mid[1] * DT

    def whole(value, step):                              # FAST.Farm needs nested grids
        return round(int(round(value / step, 6)) * step, 4)
    coarse = whole(mid[0] * dt, fine)
    start = whole(math.floor(x.min() - D - LOW["upstream"] * D), coarse)
    end = whole(x.max() + D + LOW["downstream"] * D, coarse)
    pos = pos - [0.0, (low + high) / 2]
    return b | dict(dx=coarse, dx_high=fine, x0=start, nx=math.ceil((end - start) / coarse) + 1, pos=pos,
                    nx_high=math.ceil((extent / 2 + 1) * D / fine) + 1,
                    corner=pos - [extent * D / 2, HIGH["spacing"] * (b["ny_high"] - 1) / 2])


def turbsim(c, ny, nz, spacing, dt, time, **changes):
    width, height = spacing * (ny - 1), spacing * (nz - 1)
    hub = BOTTOM - min(width, height) / 2 + height       # TurbSim places the grid relative to this height
    return openfast.turbsim(F["turbsim"] | dict(
        RandSeed1=c["seed"], NumGrid_Z=nz, NumGrid_Y=ny, TimeStep=dt, AnalysisTime=time, HubHt=hub, GridHeight=height,
        GridWidth=width, IECturbc=c["ti"], RefHt=HUB, URef=c["ws"], PLExp=SHEAR) | changes)


def main_file(c, b):
    """FAST.Farm input file; the wake model keeps its default constants."""
    n, wake = len(b["pos"]), F["wake"]
    planes = math.ceil(wake["length"] * D / (b["dt"] * c["ws"] * 5 / 6))
    text = ["FAST.Farm v3.4.1 input file", "", "--- SIMULATION CONTROL ---", "False Echo", "FATAL AbortLevel", f"{F['time']} TMax",
            "False UseSC", "3 Mod_AmbWind", "2 Mod_WaveField", "0 Mod_SharedMooring", "--- SUPER CONTROLLER ---", "unused SC_FileName",
            "--- SHARED MOORING SYSTEM ---", '"" SharedMoorFile', "0.04 DT_Mooring", "--- AMBIENT WIND: VTK ---", "3.0 DT_Low-VTK",
            "0.1 DT_High-VTK", "unused WindFilePath", "False ChkWndFiles", "--- AMBIENT WIND: INFLOWWIND ---",
            f"{b['dt']} DT_Low", f"{DT} DT_High", f"{b['nx']} NX_Low", f"{b['ny']} NY_Low", f"{b['nz']} NZ_Low",
            f"{b['x0']} X0_Low", f"{math.floor(-LOW['spacing'] * (b['ny'] - 1) / 2)} Y0_Low", f"{BOTTOM} Z0_Low",
            f"{b['dx']} dX_Low", f"{LOW['spacing']} dY_Low", f"{LOW['spacing']} dZ_Low",
            f"{b['nx_high']} NX_High", f"{b['ny_high']} NY_High", f"{b['nz_high']} NZ_High", '"InflowWind.dat" InflowFile',
            "--- WIND TURBINES ---", f"{n} NumTurbines", "WT_X WT_Y WT_Z WT_FASTInFile X0_High Y0_High Z0_High dX_High dY_High dZ_High",
            "(m) (m) (m) (string) (m) (m) (m) (m) (m) (m)"]
    text += [f'{x:.6f} {y:.6f} 0 "T{i}.fst" {x0:.4f} {y0:.4f} {BOTTOM} {b["dx_high"]:.4f} {HIGH["spacing"]} {HIGH["spacing"]}'
             for i, ((x, y), (x0, y0)) in enumerate(zip(b["pos"], b["corner"]), 1)]
    text += ["--- WAKE DYNAMICS ---", "1 Mod_Wake", f"{wake['dr']} dr", f"{wake['radii']} NumRadii", f"{planes} NumPlanes",
             f"{round(wake['filter'] * c['ws'] / (D / 2), 5)} f_c"]
    text += [f"DEFAULT {k}" for k in wake["default"][:19]] + ["--- CURLED WAKE ---"] + [f"DEFAULT {k}" for k in wake["default"][19:]]
    text += ["--- VISUALIZATION ---", "False WrDisWind", "0 NOutDisWindXY", "150.0 OutDisWindZ", "0 NOutDisWindYZ", "0.0 OutDisWindX",
             "0 NOutDisWindXZ", "0.0 OutDisWindY", "DEFAULT WrDisDT", "--- OUTPUT ---", "False SumPrint", "99999.9 ChkptTime", "0.0 TStart",
             "1 OutFileFmt", "True TabDelim", '"ES10.3E2" OutFmt', "DEFAULT OutAllPlanes", "0 NOutRadii", "0 OutRadii", "0 NOutDist",
             "240.0 OutDist", "0 NWindVel", "0.0 WindVelX", "0.0 WindVelY", "150.0 WindVelZ", "OutList"]
    return "\n".join(text + [f'"RtVAmbT{i}, TIAmbT{i}"' for i in range(1, min(n, 9) + 1)] + ["END", ""])


def write(c, target):
    """Write all input files of run c except the boxes at the turbines, which need the finished large box."""
    target = Path(target)
    openfast.prepare(target)
    (target / "wind").mkdir(exist_ok=True)
    c = c | dict(mooring=moorings(c))
    moored, x = wind_frame(c)
    pos = rotated(c["positions"], c["wd"]) + np.array(x)[:, 15:17]
    b, template = boxes(c, pos), openfast.templates()
    state = openfast.initial_state(c["ws"]) | dict(PtfmSurge=0, PtfmSway=0, PtfmYaw=0)
    waves = dict(WaveHs=c["hs"], WaveTp=c["tp"], PotFile='"HydroData_global/Activefloat_00"') | {
        f"WaveSeed({i})": s for i, s in enumerate(c["wave_seeds"], 1)}
    wind = dict(Filename_BTS='"wind"', WindVziList=HUB)
    library = Path(openfast.controller_library())
    counts = [segments(rows) if c["clear_segments"] else None for rows in moored]
    for i, rows in enumerate(moored, 1):
        own = target / f"control/T{i}/{library.name}"                            # one copy each, ROSCO keeps its state in the library
        own.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(library, own)
        openfast.write_turbine(target, f"T{i}", template, rows, segments=counts[i - 1], changes=dict(
            ElastoDyn=state | dict(Azimuth=c["azimuth"][i - 1]), HydroDyn=waves, InflowWind=wind,
            ServoDyn=dict(DLL_FileName=f'"{own.relative_to(target)}"')))
    if (fortran := library.parents[2] / "rosco.libs").is_dir():                  # the installed library looks for these two folders up
        shutil.copytree(fortran, target / "rosco.libs", dirs_exist_ok=True)
    shutil.copy(target / "T1_InflowWind.dat", target / "InflowWind.dat")
    (target / "wind/Low.inp").write_text(turbsim(c, b["ny"], b["nz"], LOW["spacing"], b["dt"], F["time"] + b["dt"]))
    (target / "FF.fstf").write_text(main_file(c, b))
    run = c | dict(lines=moored, segments=counts, x=x, pos=pos.tolist(), grid=[b["ny_high"], b["nz_high"]], box_pos=b["pos"].tolist())
    (target / "run.json").write_text(json.dumps(run, indent=1))


def read_wind(path):
    """TurbSim .bts file: velocities (component, time, y, z), time step and the coordinates y and z."""
    raw = Path(path).read_bytes()
    _, nz, ny, tower, nt, dz, dy, dt, _, _, bottom, *scale = struct.unpack("<h4l12f", raw[:66])
    size = struct.unpack("<l", raw[66:70])[0]
    u = np.frombuffer(raw, "<i2", offset=70 + size).reshape(nt, 3 * (ny * nz + tower))[:, :3 * ny * nz].reshape(nt, nz, ny, 3)
    u = (u.transpose(3, 0, 2, 1) - np.array(scale[1::2])[:, None, None, None]) / np.array(scale[::2])[:, None, None, None]
    return u, round(dt, 6), dy * (np.arange(ny) - (ny - 1) / 2), bottom + dz * np.arange(nz)


def turbine_boxes(target):
    """TurbSim files of the boxes at the turbines; each follows the wind of the large box at the rotor, delayed by the distance."""
    target, c = Path(target), json.loads((Path(target) / "run.json").read_text())
    u, dt, ys, zs = read_wind(target / "wind/Low.bts")
    time = np.round(np.arange(u.shape[1]) * dt, 6)
    fine = np.arange(0.0, time[-1] + DT, DT)
    speed = u[0, :, len(ys) // 2, len(zs) // 2].mean()
    k = np.abs(zs - HUB).argmin()
    for i, (x, y) in enumerate(c["box_pos"], 1):
        j = np.abs(ys - y).argmin()
        delay = round((x - LOW["upstream"] * D) / speed / dt)
        series = [np.interp(fine, time, np.roll(v, delay)) for v in u[:, :, j, k]]
        text = ["TurbSim time series", "", "", "3 nComp", "1 nPoints", "1 RefPtID", "Pointyi Pointzi", "(m) (m)", f"{ys[j] - y:.5f} {zs[k]:.5f}",
                "--- Time series ---", "Time u v w", "(s) (m/s) (m/s) (m/s)"]
        text += [f"{t:.2f} {a:.5f} {b:.5f} {w:.5f}" for t, a, b, w in zip(fine, *series)]
        (target / f"wind/T{i}.txt").write_text("\n".join(text) + "\n")
        (target / f"wind/HighT{i}.inp").write_text(turbsim(c, *c["grid"], HIGH["spacing"], DT, time[-1], TurbModel='"TIMESR"',
                                                           UserFile=f'"T{i}.txt"'))


def simulate(target, turbsim="turbsim", fastfarm="FAST.Farm"):
    """Run TurbSim and FAST.Farm in the folder written by `write`."""
    target = Path(target)
    subprocess.run([turbsim, "Low.inp"], cwd=target / "wind", check=True)
    turbine_boxes(target)
    for path in sorted((target / "wind").glob("HighT*.inp")):
        subprocess.run([turbsim, path.name], cwd=path.parent, check=True)
    subprocess.run([fastfarm, "FF.fstf"], cwd=target, check=True)
