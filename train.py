"""One-command surrogate training entry point."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "src" / "GCOAM_代理模型训练_主动学习V2"


def main() -> None:
    for name in ("train_surrogates.py", "calibrate_uncertainty.py", "add_xgboost.py"):
        subprocess.run([sys.executable, str(STAGE / name)], cwd=STAGE, check=True)
    for item in (STAGE / "models").iterdir():
        if item.is_file():
            shutil.copy2(item, ROOT / "models" / item.name)
    print("Training complete; model artifacts synchronized to models/.")


if __name__ == "__main__":
    main()
