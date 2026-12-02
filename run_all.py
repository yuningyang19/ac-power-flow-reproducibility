"""Run all experiments that populate the paper's tables."""

import sys
from run_experiment import main

if __name__ == "__main__":
    sys.argv.insert(1, "all")
    main()
