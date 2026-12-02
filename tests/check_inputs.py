"""Check the PGLib files and the pinned MATPOWER case inventory."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PGLIB = ROOT / "data/pglib-opf"
REVISION = "1a828c7af590714499284e36ee9c81273388c594"


def main():
    matpower = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/upstream/matpower"
    revision = subprocess.check_output(["git", "-C", str(matpower), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Unexpected MATPOWER revision {revision}")
    config = json.loads((ROOT / "config/experiments.json").read_text())
    catalogue = [row["case"] for row in config["large"]]
    for group in ("ablation", "moving_polar", "tracking_small", "preset_large", "memory"):
        catalogue.extend(config[group])
    for case in sorted(set(catalogue)):
        library = matpower / "data" if not case.startswith("pglib_") else PGLIB
        if not (library / f"{case}.m").is_file():
            raise FileNotFoundError(library / f"{case}.m")
    for line in (PGLIB / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((PGLIB / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bad checksum for {name}")
    print("Pinned case inventory and PGLib checksums verified.")


if __name__ == "__main__":
    main()
