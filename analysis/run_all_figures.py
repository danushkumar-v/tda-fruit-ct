"""Regenerate every report figure in one command.

    python analysis/run_all_figures.py [--only flow,dataset,performance,gradcam]

Each stage is independent; pass --only to run a subset.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

# Make sibling modules importable whether run as a script or a module.
sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGES = {
    "flow": "make_flow_diagram",
    "dataset": "make_dataset_figures",
    "performance": "make_performance_figures",
    "gradcam": "make_gradcam_figures",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated subset of stages: " + ", ".join(STAGES),
    )
    args = parser.parse_args()

    wanted = [s.strip() for s in args.only.split(",") if s.strip()] or list(STAGES)
    bad = [s for s in wanted if s not in STAGES]
    if bad:
        parser.error(f"unknown stage(s): {bad}. choose from {list(STAGES)}")

    for stage in wanted:
        module_name = STAGES[stage]
        print(f"\n=== {stage}  ({module_name}) ===")
        start = time.time()
        module = importlib.import_module(module_name)
        module.main()
        print(f"=== {stage} done in {time.time() - start:.1f}s ===")


if __name__ == "__main__":
    main()
