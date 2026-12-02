# AC Power Flow Reproducibility

Numerical experiments for *Certifying AC Power Flow Solvability over a Loading Interval with a Single Containment Check*, by Yuning Yang. The Python implementation includes the moving and scaled polytope test, its fixed-region ablation, the comparison methods, and interfaces to four authors' implementations. MATLAB prepares the operating points and continuation power flow (CPF) references.

## Quick start

Use Python 3.14, MATLAB R2025a, Git, and a C++17 compiler on Linux or macOS. Put `matlab` on your PATH or pass `--matlab /path/to/matlab`.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
./data/download_matpower.sh
python tests/check_inputs.py
python run_experiment.py small-tracking --cases case9 --output results/smoke
```

The example builds a nominal 9-bus case from the original MATPOWER data, computes the CPF reference, and runs the moving endpoint test and Guillemot–Lairez comparison on three directions. See [data sources](data/README.md) for the precise case and software versions.

## Reproduce the experiments

| Entry point under `experiments/` | Paper experiment |
| --- | --- |
| [01_ablation/run_this_experiment.py](experiments/01_ablation/run_this_experiment.py) | Table I, four formulation steps on the 6,468-bus grid |
| [02_moving_polar/run_this_experiment.py](experiments/02_moving_polar/run_this_experiment.py) | Table II, fixed and moving polar comparisons, preset targets, and 32-interval refinement |
| [03_large_panel/run_this_experiment.py](experiments/03_large_panel/run_this_experiment.py) | Table III, 27 grids, 81 loading directions, and 14 implementations |
| [04_operating_limits/run_this_experiment.py](experiments/04_operating_limits/run_this_experiment.py) | Table IV, margins under common voltage, reactive-power, and branch limits |
| [05_operating_targets/run_this_experiment.py](experiments/05_operating_targets/run_this_experiment.py) | Table V, pass counts at fractions of the first operating limit |

```sh
python experiments/02_moving_polar/run_this_experiment.py --cases case118
python experiments/05_operating_targets/run_this_experiment.py
python run_all.py
```

Each run writes per-method records and a `summary.csv` under `results/paper/<experiment>/`. Table III also generates `paired.csv`. Use `--output` to select a different directory and `--seconds` for short tests. Use a fresh output directory when changing settings. See [experiment details](docs/EXPERIMENTS.md) for budgets, additional comparisons, and resource requirements. The full timetable includes many wall-clock-limited searches, and the largest completed grids require a high-memory machine.

## Comparison implementations

The five tables use the sparse implementations in [algorithms](algorithms). The four upstream software adaptations are available through [third_party](third_party), with pinned sources, adapter commands, and an explanation of the quantities recorded. See [code provenance](THIRD_PARTY.md).
