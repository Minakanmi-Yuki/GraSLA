"""Bind this process to the selected benchmark checkout."""
import os
from pathlib import Path

__path__ = [str(Path(os.environ["GRASLA_BENCHMARK_ROOT"]) / "libero")]
