"""Regenerate inputs, run a paper experiment, and summarize its table."""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "algorithms/certificate_benchmark"
MATLAB_CODE = ROOT / "experiments/matlab"
DATA = ROOT / "data/pglib-opf"
CONFIG = json.loads((ROOT / "config/experiments.json").read_text())
TARGET_PLAN = json.loads((ROOT / "config/operating_target_plan.json").read_text())
LARGE = {row["case"]: row for row in CONFIG["large"]}
POLAR = ("nguyen", "lee", "lee_local", "lee_exact_polar", "absorb_slope", "predictor_center")
RECT = ("zhu2026", "degree2024")
TRACK = ("duff_lee_fixed2024", "duff_lee_tilted2024", "guillemot_lairez2024", "kisun2025")
BOX = ("fixed_box", "moving_box")
OP = ("nguyen", "lee_exact_polar", "lee_exact_polar_moving", "absorb_slope", "predictor_center")
PANELS = {
    "ablation": CONFIG["ablation"],
    "moving-polar": CONFIG["moving_polar"],
    "large": list(LARGE),
    "dnt": [case for case, entry in LARGE.items() if entry.get("include_in_dnt", True)],
    "small-tracking": CONFIG["tracking_small"],
    "preset-large": CONFIG["preset_large"],
    "op-limits": CONFIG["operating"],
    "op-targets": [Path(case).name for case in TARGET_PLAN["pglib_sources"]],
    "memory": CONFIG["memory"],
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def quoted(value):
    return "'" + str(value).replace("'", "''") + "'"


class Run:
    def __init__(self, args, panel):
        self.matpower = args.matpower.resolve()
        self.matlab = args.matlab
        self.panel = panel
        self.output = args.output.resolve()
        self.cases = args.cases or PANELS[panel]
        self.seconds = args.seconds
        self.check_matpower = args.check_matpower
        self.inputs = self.output / "inputs"
        self.raw = self.output / panel / "raw"
        self.inputs.mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.env = os.environ.copy()
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            self.env[key] = "1"

    def command(self, *args, env=None):
        command = [str(arg) for arg in args]
        print("+", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=self.env if env is None else env, check=True)

    def python(self, module, *args, env=None):
        self.command(sys.executable, BENCH / (module + ".py"), *args, env=env)

    def matlab_call(self, name, *args):
        values = ",".join(str(value) if isinstance(value, int) else
                          value if isinstance(value, str) and value.startswith("{") else
                          quoted(value) for value in args)
        expression = f"addpath({quoted(MATLAB_CODE)}); {name}({values}); disp('PF_MATLAB_COMPLETE');"
        command = [self.matlab, "-nojvm", "-batch", expression]
        print("+", " ".join(command), flush=True)
        completed = subprocess.run(command, cwd=ROOT, env=self.env, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(completed.stdout, end="", flush=True)
        if completed.returncode and "PF_MATLAB_COMPLETE" not in completed.stdout.splitlines():
            completed.check_returncode()
        if completed.returncode:
            print("MATLAB reported a process error after completing the batch command.", flush=True)

    def nominal(self, case):
        source = self.inputs / f"{case}_dir0.mat"
        reference = self.inputs / f"{case}.csv"
        entry = LARGE.get(case, {})
        if not source.is_file() and "prepared_input" in entry:
            prepared = ROOT / "data/benchmark_inputs" / entry["prepared_input"]
            shutil.copyfile(prepared, source)
        if reference.is_file() and source.is_file():
            rows = read_csv(reference)
            if len(rows) == 3 and all(row["state"] == "nose" for row in rows):
                return source, reference
        reference_kind = entry.get("reference", "archived_cpf")
        if case in CONFIG["memory"]:
            reference_kind = "matpower_two_steps"
        mode = {"archived_cpf": "archive", "matpower_two_steps": "matpower",
                "polar_two_steps": "polar"}[reference_kind]
        memory_only = case in CONFIG["memory"]
        anchored = mode == "archive" and case in LARGE
        if not source.is_file() or (mode == "matpower" and not memory_only):
            self.matlab_call("export_nominal_panel", self.matpower, DATA, self.inputs,
                             case, mode, int(anchored or memory_only))
        elif mode == "archive" and not anchored:
            self.matlab_call("export_nominal_panel", self.matpower, DATA, self.inputs, case, mode)
        if memory_only:
            return source, None
        if anchored:
            folder = self.inputs / "cpf-anchors"
            folder.mkdir(exist_ok=True)
            self.command(sys.executable, ROOT / "algorithms/large_normal/trace.py", source, folder)
            self.matlab_call("fold_from_anchors", self.matpower, source, folder, case, reference)
        if mode == "polar" or any(row["state"] != "nose" for row in read_csv(reference)):
            path = self.inputs / f"{case}-polar.csv"
            steps = entry.get("arc_steps", [0.09, 0.07])
            self.python("polar_reference", path, source, "--directions", 0, 1, 2, "--arc-steps", *steps)
            buses = len(loadmat(source, variable_names=["bus"])["bus"])
            original = read_csv(reference) if reference.is_file() else []
            total = original[0]["source_buses"] if original else (3375 if case == "case3375wp" else buses)
            rows = [dict(case=case, source_buses=total, buses=buses, direction=row["direction"],
                         cpf_coarse=row["cpf_a"], cpf=row["cpf_b"],
                         state="nose" if row["state"] == "consistent" else "cpf_disagrees")
                    for row in read_csv(path)]
            if any(row["state"] != "nose" for row in rows):
                raise ValueError(f"Numerical fold check failed for {case}: see {path}")
            write_csv(reference, rows)
        return source, reference

    def box_library(self):
        build = self.output / "build"
        build.mkdir(exist_ok=True)
        library = build / ("triangular.dylib" if sys.platform == "darwin" else "triangular.so")
        source = ROOT / "native/triangular.cpp"
        if not library.exists() or library.stat().st_mtime < source.stat().st_mtime:
            self.command(os.environ.get("CXX", "c++"), "-O3", "-DNDEBUG", "-std=c++17",
                         "-shared", "-fPIC", source, "-o", library)
        return library

    def large(self, case, methods):
        source, reference = self.nominal(case)
        for method in methods:
            extra = []
            if method in BOX:
                cap = LARGE[case]["legacy_seconds"]
                extra = ["--box-library", self.box_library()]
            else:
                cap = 360 if method in POLAR else 120
            result = self.raw / f"{case}-{method}.csv"
            self.python("large_tracking_panel", source, reference, result, method,
                        "--seconds", self.seconds or cap, *extra)

    def ablation(self, case):
        source, reference = self.nominal(case)
        for variant, threads in [("published", 6), ("shared_lambda", 6),
                                 ("absorb_slope", 6), ("predictor_center", 6)]:
            script = ROOT / "algorithms/load_coupling/compare_load.py"
            env = self.env | {"VECLIB_MAXIMUM_THREADS": str(4 if variant == "predictor_center" else 5)}
            self.command(sys.executable, script, source.parent, source.parent,
                         self.raw / f"{case}-{variant}.csv", "--cases", case, "--levels", 0,
                         "--seconds", self.seconds or 75, "--variants", variant,
                         "--reference", reference, "--coefficient-threads", threads, env=env)

    def moving_anchor(self, case):
        source, reference = self.nominal(case)
        budget = 25 if case in ("case118", "case300") else 75
        anchor_dir = self.output / "moving-polar" / "anchor"
        anchor = anchor_dir / f"{case}-0-predictor_center.csv"
        if not anchor.exists():
            self.python("mixed", source.parent, source.parent, anchor_dir, "--cases", case,
                        "--levels", 0, "--methods", "predictor_center", "--reference",
                        reference, "--directions", 22, "--seconds", self.seconds or budget)
        return source, anchor

    def preset_large(self, case):
        source, anchor = self.moving_anchor(case)
        self.python("lee_local", source, self.raw / f"{case}-predictor_center.csv",
                    "predictor_center", "--anchor", anchor,
                    "--seconds", self.seconds or 360, "--targets-only")

    def moving_polar(self, case):
        source, anchor = self.moving_anchor(case)
        for method in ("lee_exact_polar", "lee_exact_polar_moving", "predictor_center"):
            self.python("lee_local", source, self.raw / f"{case}-{method}.csv", method,
                        "--anchor", anchor, "--seconds", self.seconds or 360)
        flags = [] if case in ("case118", "case300", "case1354pegase") else ["--targets-only"]
        self.python("lee_local", source, self.raw / f"{case}-refinement.csv", "lee_exact_polar_moving",
                    "--anchor", anchor, "--slabs", 32, "--seconds", self.seconds or 360, *flags)

    def op_input(self, folder, cases):
        folder.mkdir(exist_ok=True)
        sources = [next((name for name in TARGET_PLAN["pglib_sources"] if Path(name).name == case), case)
                   for case in cases]
        missing = [name for name in sources if not any(
            (folder / (Path(name).name + suffix)).is_file() for suffix in (".mat", ".excluded")
        )]
        if missing:
            cells = "{" + ",".join(quoted(name) for name in missing) + "}"
            self.matlab_call("export_operating_limits", self.matpower, DATA, folder, cells)

    def operating_limits(self):
        folder = self.inputs / "operating"
        self.op_input(folder, self.cases)
        for case in self.cases:
            for method in OP:
                result = self.raw / f"{case}-{method}.csv"
                if not result.is_file():
                    self.python("operating_limits", folder / f"{case}.mat", result, method,
                                "--seconds", self.seconds or 360)
            if self.check_matpower:
                self.matlab_call("check_operating_references", self.matpower, folder,
                                 self.raw / f"{case}-predictor_center.csv")

    def operating_targets(self):
        folder = self.inputs / "targets"
        self.op_input(folder, self.cases)
        frozen = self.output / "op-targets" / "targets.csv"
        self.python("operating_limit_targets", "freeze", folder, frozen)
        if self.check_matpower:
            self.matlab_call("check_operating_references", self.matpower, folder, frozen)
        cases = {row["case"] for row in read_csv(frozen) if row["status"] == "eligible"}
        for case in sorted(cases.intersection(self.cases)):
            for method in OP:
                self.python("operating_limit_targets", "run", folder / f"{case}.mat", frozen,
                            method, self.raw / f"{case}-{method}.csv", "--seconds",
                            self.seconds or 360)

    def dnt(self):
        previous = self.raw
        self.raw = self.output / "large" / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        for case in self.cases:
            self.large(case, ("predictor_center",))
        self.python("dnt_pairs", self.inputs, previous / "dnt.csv", "--margins", self.raw,
                    "--cases", *self.cases, "--sdp-max-states", 0)
        self.raw = previous

    def memory(self):
        from mixed import Grid, methods
        for case in self.cases:
            source, _ = self.nominal(case)
            try:
                methods(Grid(loadmat(source)), "predictor_center", 4)
            except MemoryError as error:
                write_csv(self.raw / f"{case}.csv", [dict(case=case, status="setup_refused",
                                                        reason=str(error))])
            else:
                raise RuntimeError(f"Expected the paper memory cap to refuse {case}")

    def run(self):
        if self.panel == "op-limits":
            self.operating_limits()
        elif self.panel == "op-targets":
            self.operating_targets()
        elif self.panel == "dnt":
            self.dnt()
        elif self.panel == "memory":
            self.memory()
        else:
            for case in self.cases:
                if self.panel == "large":
                    self.large(case, POLAR + RECT + BOX + TRACK)
                elif self.panel == "small-tracking":
                    self.large(case, ("predictor_center", "guillemot_lairez2024"))
                elif self.panel == "preset-large":
                    self.preset_large(case)
                elif self.panel == "ablation":
                    self.ablation(case)
                else:
                    self.moving_polar(case)
        self.command(sys.executable, ROOT / "summarize.py", self.panel, self.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(*PANELS, "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/paper")
    parser.add_argument("--matpower", type=Path, default=ROOT / "data/upstream/matpower")
    parser.add_argument("--matlab", default=os.environ.get("MATLAB", "matlab"))
    parser.add_argument("--cases", nargs="+", help="run a subset of the selected experiment")
    parser.add_argument("--check-matpower", action="store_true",
                        help="also verify operating-limit events with independent MATPOWER PF solves")
    parser.add_argument("--seconds", type=float, help="override online budgets for a short test")
    args = parser.parse_args()
    if args.cases and (args.experiment == "all" or not set(args.cases) <= set(PANELS[args.experiment])):
        parser.error("--cases must be a subset of one experiment")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    if not (args.matpower / "install_matpower.m").is_file():
        parser.error("use data/download_matpower.sh or provide --matpower")
    sys.path.insert(0, str(BENCH))
    for panel in (PANELS if args.experiment == "all" else [args.experiment]):
        Run(args, panel).run()


if __name__ == "__main__":
    main()
