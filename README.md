# WE-PIG-NN

Surrogate model and design search for floating wind farms of IEA 15 MW turbines on the Activefloat platform in 200 m water
depth. For every turbine it predicts the mean power, five structural and three mooring-line damage-equivalent loads (DEL) and
the mean surge, sway and yaw. Physical models of wakes, moorings and platform dynamics supply the features. A small network
corrects the predictions of the single-turbine networks from [WE-MLP-ST](https://github.com/Akaya1001/WE-MLP-ST).

## Install and use the published models

```bash
pip install .                                 # also installs WE-MLP-ST; add [raft] or [test] for the optional parts
```

Download `aufgabe_rot_vorab.zip` from [Zenodo 25457031](https://doi.org/10.5281/zenodo.25457031) and unpack it. Its folder
`models` holds the farm models.

```bash
python -m wepignn design models               # yield, damage, chain mass, cost and clearances of all designs of the thesis
python -m wepignn predict models rotated_52_dff3 --ws 11 --wd 270      # the 12 targets of every turbine (node MLP)
python -m wepignn rotate models layout_only_dff3                       # closest mooring rotation that keeps the clearances
```

Write your own farms in the format of [`designs.yml`](wepignn/designs.yml) and pass the file with `--file`. LCOE and NPV refer to the
first design of the file, here `grid`. `--raft` replaces the fast estimate of the platform dynamics by the frequency-domain model.

## Reproduce

All constants are in [`wepignn/config.yml`](wepignn/config.yml); each block names the thesis table it belongs to
(numbering of 30 December 2026). To change constants, write only these entries into a file of your own and set the environment variable
`WEPIGNN_CONFIG` to its path. Turbine, sea-state and OpenFAST settings are in the `config.yml` of WE-MLP-ST.

| Step | Command | Thesis |
|---|---|---|
| Input files of the 536 campaign runs | `python -m wepignn plan runs` | campaign, 468 open and 68 held-out runs |
| TurbSim and FAST.Farm | `python -m wepignn simulate runs/60` | |
| Loads and features, replay of nearly slack lines | `python -m wepignn features runs tables --raft` | DEL_clean |
| Cross-validation, training, calibration | `python -m wepignn train tables models` | accuracy, equivalence test, intervals, extreme values |
| Assessment of the designs | `python -m wepignn design models` | design tables, cost |
| Search | `python -m wepignn search models layout found.yml` | re-optimization; `codesign` for the first search |
| Input files of the final designs | `python -m wepignn plan site --site` | runs with chains for a design fatigue factor of 3 |
| Damage and paired comparison | `python -m wepignn verify site` | damage ratios and yield |

The simulation results are not published, so training needs your own runs. A farm of nine turbines takes about 7 core hours in
FAST.Farm plus the wind fields.

You need

- the [COREWIND model](https://doi.org/10.5281/zenodo.4322585) (CC BY-NC-ND 4.0, therefore not included); set `WEMLP_MODEL` to
  its folder `OpenFASTModel_v1`,
- FAST.Farm v3.4.1 built from the OpenFAST source with [`patches/openfast-3.4.1.patch`](patches/openfast-3.4.1.patch), TurbSim v3.5.3
  and `pip install rosco==2.10.4`,
- `pip install ".[raft]"` for `--raft`,
- for the replay the package `moordyn_fix` from [MoorDyn-Fix](https://github.com/Akaya1001/MoorDyn-Fix) on the `PYTHONPATH`, with its
  library for MoorDyn from OpenFAST v3.5.3. Newer MoorDyn versions change single lines by up to 3 %. With `clear_segments: true`
  in `config.yml` new runs need no replay.

| File | Content |
|---|---|
| `campaign.py`, `fastfarm.py` | random farms, runs of the final designs, TurbSim and FAST.Farm input files |
| `targets.py` | results to targets, replay of nearly slack lines |
| `wakes.py`, `physics.py` | wakes, mooring statics, platform dynamics, coupling of wake and platform position |
| `graph.py`, `model.py` | features, node MLP and compact graph network |
| `boosting.py`, `conformal.py`, `extremes.py` | verification model, prediction intervals, hourly extreme values |
| `train.py`, `metrics.py` | cross-validation, training, error measures, paired bootstrap |
| `design.py`, `designs.yml` | assessment, clearances, search, all designs |
| `verify.py` | fatigue damage and yield from the FAST.Farm runs |

## Limits

- Not included: the first version of the farm model, the ensemble of ten learners, the comparison models from the literature, the
  ablation study, the coupled sample that checks the replayed line loads, the hyperparameter search and the figure and cluster
  scripts.
- The designs of the first search are stored in `designs.yml`. That search used an older model, and the published models contain no
  model for extreme values. A new search therefore takes another path, while the stored designs reproduce the tables.
- One assessment of a nine-turbine design takes 5 to 20 s on one core. The full re-optimization needs about 3,800 of them, the first
  search about 450; both use all processes set with `--workers`.
- Retraining gives slightly different errors, depending on seed and hardware. In our check on a CPU, the damage error E2 of the node MLP
  was 0.171 instead of 0.170.

MIT licence, see [LICENSE](LICENSE). Parts of the network code are derived from [windfarm-gnn](https://github.com/gduthe/windfarm-gnn).
