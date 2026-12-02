"""Export a matched loading ray and launch an upstream author's program."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUFFIX = {"duff-lee": ".m2", "algpath": ".json", "kl-apriori": ".jl", "lee-fixed": ".jl"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=SUFFIX)
    parser.add_argument("input", type=Path, help="nominal _dir0.mat from run_experiment")
    parser.add_argument("output", type=Path, help="directory for the generated input and log")
    parser.add_argument("--target", required=True, type=float)
    parser.add_argument("--direction", type=int, choices=range(3), default=0)
    parser.add_argument("--seconds", type=float, default=120.)
    parser.add_argument("--duff-step", default="1/30")
    parser.add_argument("--upstream", type=Path, default=ROOT / "upstream")
    parser.add_argument("--julia", default=os.environ.get("JULIA", "julia"))
    parser.add_argument("--m2", default="M2")
    parser.add_argument("--algpath", type=Path)
    parser.add_argument("--lee-project", type=Path, default=ROOT)
    parser.add_argument("--algpath-reckless", action="store_true")
    args = parser.parse_args()
    if not args.target > 0 or not args.seconds > 0:
        parser.error("target and seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    upstream = args.upstream.resolve()
    name = args.method
    path = args.output.resolve() / (name + SUFFIX[name])
    export = [sys.executable, str(ROOT / "adapters/author_tracking_inputs.py"), name,
              str(args.input.resolve()), str(path), "--target", str(args.target),
              "--direction", str(args.direction)]
    if name == "duff-lee":
        export += ["--duff-source", str(upstream / "duff-lee/krawczykHomotopy.m2"),
                   "--duff-step", args.duff_step]
        command = [args.m2, "--script", str(path)]
    elif name == "algpath":
        binary = args.algpath or upstream / "algpath/target/release/algpath"
        command = [str(binary.resolve()), "--jobs", "1", "--stats", "--hide-solutions"]
        if args.algpath_reckless:
            command.append("--reckless")
        command.append(str(path))
    elif name == "kl-apriori":
        project = upstream / "certified-tracking"
        command = [args.julia, f"--project={project}", str(path),
                   str(project / "examples/complexity_higher_order_predictor.jl")]
    else:
        command = [args.julia, f"--project={args.lee_project.resolve()}",
                   str(ROOT / "adapters/author_lee_fixed.jl"),
                   str(upstream / "powerflowcvxrs/src/main.jl"), str(path)]
    subprocess.run(export, check=True)
    log = args.output / (name + ".log")
    with log.open("w") as stream:
        try:
            done = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                  timeout=args.seconds, check=False)
        except subprocess.TimeoutExpired:
            print(f"Time limit reached; inspect any accepted prefix in {log}")
            return 124
    print(log)
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
