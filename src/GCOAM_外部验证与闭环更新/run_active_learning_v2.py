#!/usr/bin/env python3
"""Select 30 high-information Pareto points, run V2, and freeze a 24/6 update split."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
PARETO = OUT / "GCOAM_多目标优化与Pareto筛选" / "results" / "pareto_front_full.csv"
SELECTED = OUT / "GCOAM_多目标优化与Pareto筛选" / "results" / "selected_candidates.csv"
ORIGINAL = OUT / "GCOAM_批量仿真设计" / "results" / "modeling_dataset.csv"
REVAL = OUT / "GCOAM_Pareto候选V2复算"
V2_DIR = OUT / "GCOAM_生物膜耦合模型_V2"
DATA = ROOT / "data"
RES = ROOT / "results"
sys.path.insert(0, str(OUT / "GCOAM_多目标优化与Pareto筛选"))
from optimize_pareto import rf_selected_predictions  # noqa: E402
sys.path.insert(0, str(REVAL))
from run_pareto_v2_revalidation import INPUTS, TARGETS, load_module, run_case  # noqa: E402


def read_csv(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def scale01(a):
    a = np.asarray(a, float)
    return (a - a.min()) / max(float(a.max() - a.min()), 1e-12)


def choose_design(pareto, n=30):
    X = np.array([[float(r[k]) for k in INPUTS] for r in pareto])
    # Work in the same mixed linear/log design geometry used for sampling.
    Z = X.copy()
    for key in ["effective_source_multiplier", "H2O2_decay_s_1", "O2_consumption_s_1", "glucose_consumption_s_1"]:
        Z[:, INPUTS.index(key)] = np.log10(Z[:, INPUTS.index(key)])
    Z = (Z - Z.min(0)) / np.maximum(Z.max(0) - Z.min(0), 1e-12)
    rf = rf_selected_predictions(X, ["hypoxia_relief_points"])["hypoxia_relief_points"]
    xgb = np.array([float(r["hypoxia_relief_points_xgb"]) for r in pareto])
    disagreement = np.abs(xgb - rf)
    distance_training = np.array([float(r["nearest_training_distance"]) for r in pareto])
    acquisition = .50 * scale01(disagreement) + .30 * scale01(xgb) + .20 * scale01(distance_training)
    eligible = np.where(xgb >= 0.25)[0]
    chosen = [int(eligible[np.argmax(acquisition[eligible])])]
    while len(chosen) < n:
        remaining = np.array([i for i in eligible if i not in chosen], int)
        distance = np.sqrt(((Z[remaining, None, :] - Z[np.array(chosen)][None, :, :]) ** 2).sum(2)).min(1)
        score = acquisition[remaining] * (.35 + .65 * scale01(distance))
        chosen.append(int(remaining[np.argmax(score)]))
    return chosen, rf, disagreement, acquisition


def main():
    DATA.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    pareto = read_csv(PARETO)
    selected = read_csv(SELECTED)
    chosen, rf, disagreement, acquisition = choose_design(pareto, 30)
    # The 6 confirmation positions are fixed before any new V2 output is seen.
    confirmation_positions = {4, 9, 14, 19, 24, 29}
    design = []
    for position, idx in enumerate(chosen):
        source = pareto[idx]
        subset = "CONFIRMATION_LOCKED" if position in confirmation_positions else "UPDATE_TRAIN"
        design.append({
            "active_learning_id": f"AL{position + 1:03d}", "subset": subset,
            "source_pareto_id": source["pareto_id"],
            "acquisition_score": float(acquisition[idx]),
            "hypoxia_xgb_prediction": float(source["hypoxia_relief_points_xgb"]),
            "hypoxia_rf_prediction": float(rf[idx]),
            "hypoxia_model_disagreement": float(disagreement[idx]),
            **{key: float(source[key]) for key in INPUTS},
        })
    write_csv(DATA / "active_learning_design_30.csv", design)
    split_hash = hashlib.sha256((DATA / "active_learning_design_30.csv").read_bytes()).hexdigest()

    v2 = load_module("gcoam_v2_active_learning", V2_DIR / "run_biofilm_coupled_v2.py")
    base_cfg = json.loads((V2_DIR / "model_config.json").read_text(encoding="utf-8"))
    output = []
    for i, row in enumerate(design, 1):
        parameters = {key: float(row[key]) for key in INPUTS}
        result = run_case(v2, base_cfg, parameters, 0.2, 1.0, 1.0, row["subset"] == "CONFIRMATION_LOCKED", f"{row['active_learning_id']}_confirmation")
        output.append({**row, **result})
        print(f"completed active-learning V2 {i}/30 {row['active_learning_id']} {row['subset']} residual={result['relative_residual']:.2e}", flush=True)
    write_csv(RES / "active_learning_v2_results_30.csv", output)
    update = [r for r in output if r["subset"] == "UPDATE_TRAIN"]
    confirmation = [r for r in output if r["subset"] == "CONFIRMATION_LOCKED"]
    write_csv(DATA / "active_learning_update_results_24.csv", update)
    write_csv(DATA / "active_learning_confirmation_results_LOCKED.csv", confirmation)

    original = read_csv(ORIGINAL)
    original_fields = list(original[0])
    nominal = read_csv(REVAL / "results" / "pareto_v2_nominal_results.csv")
    appended = []
    for row in nominal:
        appended.append({"sample_id": f"PV2_{row['candidate_id']}", **{k: row[k] for k in INPUTS}, **{k: row[k] for k in TARGETS}, "data_origin": "Pareto_nominal_external_evaluated_before_retraining"})
    for row in update:
        appended.append({"sample_id": row["active_learning_id"], **{k: row[k] for k in INPUTS}, **{k: row[k] for k in TARGETS}, "data_origin": "active_learning_update_train"})
    all_fields = original_fields + (["data_origin"] if "data_origin" not in original_fields else [])
    normalized_original = [{**r, "data_origin": r.get("data_origin", "original_256_LHS")} for r in original]
    write_csv(DATA / "modeling_dataset_augmented_286.csv", normalized_original + appended, all_fields)

    log = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "selection_method": "greedy diversity-weighted acquisition on Pareto points",
        "acquisition_weights": {"XGBoost_RF_hypoxia_disagreement": 0.50, "XGBoost_predicted_hypoxia": 0.30, "nearest_training_distance": 0.20},
        "design_points": 30, "update_train_points": len(update), "locked_confirmation_points": len(confirmation),
        "augmented_training_rows": len(original) + len(appended), "split_frozen_sha256": split_hash,
        "all_converged": all(r["converged"] == 1 for r in output), "all_nonnegative": all(r["nonnegative_fields"] == 1 for r in output),
        "maximum_relative_residual": max(r["relative_residual"] for r in output),
        "rule": "The six confirmation results are excluded from the 286-row augmented training dataset.",
    }
    (RES / "active_learning_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
