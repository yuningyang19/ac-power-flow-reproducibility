"""Expose the fixed and moving box kernels to the panel runner."""
from pathlib import Path
import sys

BOX_SOURCE = Path(__file__).resolve().parents[1] / "large_certificate_compare"
sys.path.insert(0, str(BOX_SOURCE))
from boxes import Box, Model, kernels, trace
