#!/usr/bin/env python3
"""Hash the frozen pre-external-validation data, models, candidates and V2 code."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
RES = ROOT / "results"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_files():
    fixed = [
        OUT / "GCOAM_批量仿真设计" / "results" / "modeling_dataset.csv",
        OUT / "GCOAM_批量仿真设计" / "batch_config.json",
        OUT / "GCOAM_生物膜耦合模型_V2" / "run_biofilm_coupled_v2.py",
        OUT / "GCOAM_生物膜耦合模型_V2" / "model_config.json",
        OUT / "GCOAM_代理模型训练" / "training_config.json",
        OUT / "GCOAM_代理模型训练" / "models" / "preprocessing.json",
        OUT / "GCOAM_代理模型训练" / "models" / "model_selection.json",
        OUT / "GCOAM_代理模型训练" / "models" / "applicability_domain.json",
        OUT / "GCOAM_代理模型训练" / "models" / "gp_uncertainty_calibration.json",
        OUT / "GCOAM_代理模型训练" / "results" / "cross_validation_metrics.csv",
        OUT / "GCOAM_多目标优化与Pareto筛选" / "optimization_config.json",
        OUT / "GCOAM_多目标优化与Pareto筛选" / "optimize_pareto.py",
        OUT / "GCOAM_多目标优化与Pareto筛选" / "results" / "selected_candidates.csv",
        OUT / "GCOAM_多目标优化与Pareto筛选" / "results" / "pareto_front_full.csv",
        OUT / "GCOAM_多目标优化与Pareto筛选" / "results" / "v2_revalidation_queue.csv",
        ROOT / "retrain_decision_rules.json",
    ]
    model_dir = OUT / "GCOAM_代理模型训练" / "models"
    active = list(model_dir.glob("gp_*.npz"))
    active += [p for p in model_dir.glob("random_forest_*.json.gz") if p.name != "random_forest_model.json.gz"]
    active += [p for p in model_dir.glob("xgboost_*.json") if p.name != "xgboost_hyperparameters.json"]
    return sorted(set(fixed + active), key=lambda p: str(p))


def main():
    RES.mkdir(exist_ok=True)
    rows = []
    for path in selected_files():
        if not path.exists():
            raise FileNotFoundError(path)
        rows.append({
            "relative_path_from_outputs": path.relative_to(OUT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "last_modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        })
    csv_path = RES / "frozen_baseline_manifest.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": "before Pareto candidate high-resolution V2 external validation",
        "file_count": len(rows),
        "files": rows,
        "rule": "Any changed hash creates a new baseline version; never overwrite this validation baseline silently.",
    }
    (RES / "frozen_baseline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"file_count": len(rows), "csv": str(csv_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
