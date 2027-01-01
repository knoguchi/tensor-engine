"""Run one standard Metal field suite in an isolated output directory."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "benchmarks/performance/cross-platform"))
import simulations

if __name__ == "__main__":
    simulations.out = Path(sys.argv[1]).resolve()
    simulations.out.mkdir(parents=True, exist_ok=True)
    simulations.fixtures()
    simulations.measure()
