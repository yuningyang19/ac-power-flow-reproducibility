"""Run the moving-polar experiment and summarize its table."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_experiment import main

if __name__ == "__main__":
    sys.argv.insert(1, "moving-polar")
    main()
