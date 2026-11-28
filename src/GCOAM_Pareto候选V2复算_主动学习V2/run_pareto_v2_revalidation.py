#!/usr/bin/env python3
"""Run the frozen 34-job high-resolution V2 Pareto revalidation queue."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
V2_DIR = OUT / "GCOAM_生物膜耦合模型_V2"
CANDIDATES = OUT / "GCOAM_多目标优化与Pareto筛选_主动学习V2" / "results" / "selected_candidates.csv"
QUEUE = OUT / "GCOAM_多目标优化与Pareto筛选_主动学习V2" / "results" / "v2_revalidation_queue.csv"
FROZEN = ROOT / "results" / "updated_baseline_manifest.json"
EXTERNAL_DEST = OUT / "GCOAM_外部验证与闭环更新" / "data" / "final_pareto_v2_nominal_results.csv"
RES = ROOT / "results"
FIELDS = ROOT / "fields"
FIG = ROOT / "figures"

INPUTS = [
    "biofilm_thickness_um", "carrier_depth_fraction", "effective_source_multiplier",
    "H2O2_diffusion_ratio", "O2_diffusion_ratio", "glucose_diffusion_ratio",
    "H2O2_decay_s_1", "O2_consumption_s_1", "glucose_consumption_s_1",
    "GOx_activity_multiplier",
]
TARGETS = ["H_AUC_mean_mM_h", "H_AUC_max_mM_h", "H_relative50_coverage", "O2_mean_after_mM", "hypoxia_relief_points", "glucose_at_carrier_mM"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_inputs():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    expected = {r["relative_path_from_outputs"]: r["sha256"] for r in frozen["files"]}
    checks = {
        "GCOAM_多目标优化与Pareto筛选_主动学习V2/results/selected_candidates.csv": CANDIDATES,
        "GCOAM_多目标优化与Pareto筛选_主动学习V2/results/v2_revalidation_queue.csv": QUEUE,
        "GCOAM_生物膜耦合模型_V2/run_biofilm_coupled_v2.py": V2_DIR / "run_biofilm_coupled_v2.py",
        "GCOAM_生物膜耦合模型_V2/model_config.json": V2_DIR / "model_config.json",
    }
    for relative, path in checks.items():
        if sha256(path) != expected[relative]:
            raise RuntimeError(f"Frozen baseline mismatch: {relative}")


def run_case(v2, base_cfg, parameters, dx, source_factor, decay_factor, save_fields, field_name):
    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["relative_tolerance"] = 1e-8
    cfg["biofilm_diffusion_ratio"].update({
        "H2O2": parameters["H2O2_diffusion_ratio"],
        "O2": parameters["O2_diffusion_ratio"],
        "glucose": parameters["glucose_diffusion_ratio"],
    })
    cfg["biofilm_effective_first_order_s_1"].update({
        "H2O2_decay": parameters["H2O2_decay_s_1"] * decay_factor,
        "O2_consumption": parameters["O2_consumption_s_1"],
        "glucose_consumption": parameters["glucose_consumption_s_1"],
    })
    cfg["carrier_effective"]["GOx_local_first_order_s_1"] = base_cfg["carrier_effective"]["GOx_local_first_order_s_1"] * parameters["GOx_activity_multiplier"]
    bio = parameters["biofilm_thickness_um"]
    depth = max(dx, min(bio - dx, bio * parameters["carrier_depth_fraction"]))
    started = time.time()
    hs, osys, gs, unit_h, oxygen_base, unit_o, glucose, infos = v2.build_case(cfg, depth, bio=bio, dx=dx)
    metric = cfg["metrics"]
    calibration = cfg["zero_dimensional_calibration"]
    reference = cfg["carrier_effective"]["reference_tail_area_fraction"]
    source_multiplier = parameters["effective_source_multiplier"] * source_factor
    hc = calibration["H2O2_pH6"]
    oc = calibration["DeltaO2_GCO"]
    h_auc = unit_h * (v2.obs(metric["H2O2_exposure_time_s"], hc["amplitude_mol_m3"], hc["rate_s_1"], hc["shape"]) / reference) * source_multiplier / 3600
    oxygen_source = v2.obs_rate(metric["oxygen_evaluation_time_s"], oc["amplitude_mol_m3"], oc["rate_s_1"], oc["shape"]) / reference * source_multiplier
    oxygen_after = oxygen_base + unit_o * oxygen_source
    bio_mask = hs.bio_mask
    hmax = float(h_auc[bio_mask].max())
    hypoxia_threshold = metric["hypoxia_threshold_mol_m3"]
    hypoxia_base = oxygen_base[bio_mask] < hypoxia_threshold
    hypoxia_after = oxygen_after[bio_mask] < hypoxia_threshold
    relative_residual = max(info["relative_residual"] for info in infos)
    converged = all(info["converged"] for info in infos)
    nonnegative = all(np.all(field >= -1e-10) for field in [h_auc, oxygen_base, oxygen_after, glucose])
    payload = {"parameters": parameters, "dx_um": dx, "source_factor": source_factor, "decay_factor": decay_factor, "solver_tolerance": 1e-8}
    config_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    raw_path = "not_saved_metrics_only"
    if save_fields:
        target = FIELDS / f"{field_name}.npz"
        np.savez_compressed(target, x_um=hs.x, y_um=hs.y, biofilm_mask=bio_mask, carrier_head=hs.head, carrier_tail=hs.tail, H2O2_AUC_mM_h=h_auc, O2_baseline_mM=oxygen_base, O2_after_mM=oxygen_after, glucose_mM=glucose)
        raw_path = target.relative_to(ROOT).as_posix()
    return {
        "carrier_depth_um": depth,
        "effective_source_multiplier_used": source_multiplier,
        "H2O2_decay_s_1_used": parameters["H2O2_decay_s_1"] * decay_factor,
        "H_AUC_mean_mM_h": float(h_auc[bio_mask].mean()),
        "H_AUC_max_mM_h": hmax,
        "H_relative50_coverage": float((h_auc[bio_mask] >= 0.5 * hmax).mean()),
        "O2_mean_after_mM": float(oxygen_after[bio_mask].mean()),
        "hypoxia_relief_points": float(np.mean(hypoxia_base & ~hypoxia_after)),
        "glucose_at_carrier_mM": float(glucose[gs.source].mean()),
        "H_AUC_fraction_ge_0.1": float((h_auc[bio_mask] >= 0.1).mean()),
        "hypoxic_fraction_baseline": float(hypoxia_base.mean()),
        "hypoxic_fraction_after": float(hypoxia_after.mean()),
        "glucose_mean_mM": float(glucose[bio_mask].mean()),
        "grid_spacing_um": dx,
        "nx": hs.nx,
        "ny": hs.ny,
        "converged": int(converged),
        "relative_residual": relative_residual,
        "nonnegative_fields": int(nonnegative),
        "maximum_iterations": max(info["iterations"] for info in infos),
        "runtime_s": time.time() - started,
        "config_hash": config_hash,
        "raw_field_file": raw_path,
    }


def comparison_rows(all_rows, job_a, job_b):
    output = []
    by_key = {(r["candidate_id"], r["job"]): r for r in all_rows}
    candidates = sorted({r["candidate_id"] for r in all_rows if r["job"] == job_a} & {r["candidate_id"] for r in all_rows if r["job"] == job_b})
    for candidate_id in candidates:
        a, b = by_key[(candidate_id, job_a)], by_key[(candidate_id, job_b)]
        for target in TARGETS:
            va, vb = float(a[target]), float(b[target])
            output.append({"candidate_id": candidate_id, "coarse_job": job_a, "fine_job": job_b, "target": target, "coarse_value": va, "fine_value": vb, "absolute_difference": abs(va - vb), "relative_difference_to_fine": abs(va - vb) / max(abs(vb), 1e-12)})
    return output


def draw_summary(path, nominal):
    W, H = 1500, 900
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    panels = [
        ("H_AUC_mean_mM_h", True), ("H_relative50_coverage", False),
        ("O2_mean_after_mM", True), ("hypoxia_relief_points", False),
        ("glucose_at_carrier_mM", False), ("H_AUC_max_mM_h", True),
    ]
    for k, (field, log_scale) in enumerate(panels):
        col, row = k % 3, k // 3
        x0, y0, width, height = 70 + col * 490, 70 + row * 400, 390, 280
        values = np.array([float(r[field]) for r in nominal])
        plotted = np.log10(np.maximum(values, 1e-12)) if log_scale else values
        lo, hi = min(0.0, float(plotted.min())), float(plotted.max())
        draw.text((x0, y0 - 28), field + (" (log10 display)" if log_scale else ""), fill="#111827")
        draw.line((x0, y0 + height, x0 + width, y0 + height), fill="#111827", width=2)
        bar = width / len(nominal)
        for i, (record, value) in enumerate(zip(nominal, plotted)):
            bh = (value - lo) / max(hi - lo, 1e-12) * height
            left = x0 + i * bar + 8
            draw.rectangle((left, y0 + height - bh, left + bar - 16, y0 + height), fill="#2563EB")
            draw.text((left, y0 + height + 8), record["candidate_id"], fill="#374151")
    image.save(path)


def main():
    RES.mkdir(exist_ok=True)
    FIELDS.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    verify_frozen_inputs()
    v2 = load_module("gcoam_v2_revalidation", V2_DIR / "run_biofilm_coupled_v2.py")
    base_cfg = json.loads((V2_DIR / "model_config.json").read_text(encoding="utf-8"))
    candidates = {r["candidate_id"]: r for r in read_csv(CANDIDATES)}
    queue = read_csv(QUEUE)
    results = []
    overall_started = time.time()
    for index, task in enumerate(queue, 1):
        source = candidates[task["candidate_id"]]
        parameters = {key: float(source[key]) for key in INPUTS}
        save_fields = task["job"] in {"nominal", "grid_coarse_check", "grid_fine_check"}
        result = run_case(
            v2, base_cfg, parameters, float(task["grid_spacing_um"]),
            float(task["effective_source_factor"]), float(task["H2O2_decay_factor"]),
            save_fields, f"{task['candidate_id']}_{task['job']}",
        )
        row = {
            "candidate_id": task["candidate_id"], "selection_role": source["selection_role"],
            "priority": task["priority"], "model_disagreement_flag": task["model_disagreement_flag"],
            "job": task["job"], "effective_source_factor": task["effective_source_factor"],
            "H2O2_decay_factor": task["H2O2_decay_factor"], **parameters, **result,
        }
        results.append(row)
        print(f"completed {index}/{len(queue)} {task['candidate_id']} {task['job']} dx={task['grid_spacing_um']} um residual={result['relative_residual']:.2e}", flush=True)
    write_csv(RES / "v2_revalidation_results_all.csv", results)
    nominal = [r for r in results if r["job"] == "nominal"]
    nominal_export = []
    for row in nominal:
        nominal_export.append({
            "candidate_id": row["candidate_id"], "selection_role": row["selection_role"],
            **{key: row[key] for key in INPUTS}, **{key: row[key] for key in TARGETS},
            "grid_spacing_um": row["grid_spacing_um"], "converged": row["converged"],
            "relative_residual": row["relative_residual"], "nonnegative_fields": row["nonnegative_fields"],
            "runtime_s": row["runtime_s"], "config_hash": row["config_hash"],
            "raw_field_file": str((ROOT / row["raw_field_file"]).resolve()), "notes": "frozen V2 nominal external validation; not used for training",
        })
    write_csv(RES / "pareto_v2_nominal_results.csv", nominal_export)
    EXTERNAL_DEST.parent.mkdir(exist_ok=True)
    shutil.copy2(RES / "pareto_v2_nominal_results.csv", EXTERNAL_DEST)

    grid = comparison_rows(results, "grid_coarse_check", "nominal") + comparison_rows(results, "nominal", "grid_fine_check")
    write_csv(RES / "v2_grid_convergence.csv", grid)
    perturbations = [r for r in results if r["job"] not in {"nominal", "grid_coarse_check", "grid_fine_check"}]
    write_csv(RES / "v2_perturbation_results.csv", perturbations)
    quality = [{key: r[key] for key in ["candidate_id", "job", "grid_spacing_um", "nx", "ny", "converged", "relative_residual", "nonnegative_fields", "maximum_iterations", "runtime_s", "config_hash", "raw_field_file"]} for r in results]
    write_csv(RES / "solver_quality.csv", quality)
    draw_summary(FIG / "Fig_01_nominal_candidate_outputs.png", nominal)

    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "jobs": len(results),
        "nominal_candidates": len(nominal), "grid_comparison_rows": len(grid),
        "perturbation_jobs": len(perturbations), "all_converged": all(r["converged"] == 1 for r in results),
        "all_nonnegative": all(r["nonnegative_fields"] == 1 for r in results),
        "maximum_relative_residual": max(r["relative_residual"] for r in results),
        "maximum_iterations": max(r["maximum_iterations"] for r in results),
        "runtime_seconds": time.time() - overall_started,
        "external_validation_destination": str(EXTERNAL_DEST),
        "training_data_unchanged": True,
    }
    (RES / "run_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
