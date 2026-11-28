"""One-command design, Pareto screening and frozen V2 revalidation entry point."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run(stage: str, script: str) -> None:
    folder = SRC / stage
    subprocess.run([sys.executable, str(folder / script)], cwd=folder, check=True)


def main() -> None:
    run("GCOAM_多目标优化与Pareto筛选_主动学习V2", "optimize_pareto.py")

    # The optimizer rewrites the candidate set and revalidation queue. Freeze
    # those freshly generated inputs before revalidation verifies their hashes.
    run("GCOAM_Pareto候选V2复算_主动学习V2", "freeze_updated_baseline.py")

    run("GCOAM_Pareto候选V2复算_主动学习V2", "run_pareto_v2_revalidation.py")
    sources = {
        SRC / "GCOAM_多目标优化与Pareto筛选_主动学习V2" / "results" / "selected_candidates.csv": ROOT / "results" / "selected_candidates.csv",
        SRC / "GCOAM_Pareto候选V2复算_主动学习V2" / "results" / "pareto_v2_nominal_results.csv": ROOT / "results" / "pareto_v2_nominal_results.csv",
    }
    for source, destination in sources.items():
        shutil.copy2(source, destination)
    subprocess.run([sys.executable, str(ROOT / "predict.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
