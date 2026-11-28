#!/usr/bin/env python3
"""Evaluate final active-learning Pareto candidates against frozen high-resolution V2."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
PARETO = ROOT.parent / "GCOAM_多目标优化与Pareto筛选_主动学习V2" / "results" / "selected_candidates.csv"
INPUT = ROOT / "data" / "final_pareto_v2_nominal_results.csv"
RULES = ROOT / "retrain_decision_rules.json"
RES = ROOT / "results"
FIG = ROOT / "figures"

TARGETS = {
    "H_AUC_mean_mM_h": ("H_AUC_mean_mM_h_gp", "H_AUC_mean_gp_lo95", "H_AUC_mean_gp_hi95", "Gaussian_process", "continuous"),
    "H_AUC_max_mM_h": ("H_AUC_max_mM_h_gp", "H_AUC_max_gp_lo95", "H_AUC_max_gp_hi95", "Gaussian_process", "continuous"),
    "H_relative50_coverage": ("H_relative50_coverage_xgb", None, None, "XGBoost", "threshold"),
    "O2_mean_after_mM": ("O2_mean_after_mM_gp", "O2_mean_gp_lo95", None, "Gaussian_process", "continuous"),
    "hypoxia_relief_points": ("hypoxia_relief_points_xgb", None, None, "XGBoost", "threshold"),
    "glucose_at_carrier_mM": ("glucose_at_carrier_mM_gp", "glucose_gp_lo95", None, "Gaussian_process", "continuous"),
}
INPUT_KEYS = ["biofilm_thickness_um", "carrier_depth_fraction", "effective_source_multiplier", "H2O2_diffusion_ratio", "O2_diffusion_ratio", "glucose_diffusion_ratio", "H2O2_decay_s_1", "O2_consumption_s_1", "glucose_consumption_s_1", "GOx_activity_multiplier"]


def read_csv(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require_complete(actual):
    required = ["candidate_id", *INPUT_KEYS, *TARGETS, "grid_spacing_um", "converged", "relative_residual", "nonnegative_fields", "runtime_s", "config_hash", "raw_field_file"]
    missing_columns = [key for key in required if key not in actual[0]]
    blank = [(row.get("candidate_id", f"row{i+1}"), key) for i, row in enumerate(actual) for key in required if not str(row.get(key, "")).strip()]
    if missing_columns or blank:
        detail = {"missing_columns": missing_columns, "blank_required_cells_first20": blank[:20], "blank_count": len(blank)}
        raise ValueError("External V2 input is incomplete:\n" + json.dumps(detail, ensure_ascii=False, indent=2))


def parity(path, rows):
    W, H = 1200, 820
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    targets = list(TARGETS)
    for panel, target in enumerate(targets):
        rr = [r for r in rows if r["target"] == target]
        x = np.array([r["predicted"] for r in rr], float)
        y = np.array([r["v2_recalculated"] for r in rr], float)
        x0, y0, size = 70 + (panel % 3) * 390, 60 + (panel // 3) * 390, 300
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        draw.text((x0, y0 - 25), target, fill="#111827")
        draw.rectangle((x0, y0, x0 + size, y0 + size), outline="#111827", width=2)
        draw.line((x0, y0 + size, x0 + size, y0), fill="#64748B", width=2)
        for a, b, record in zip(x, y, rr):
            px = x0 + (a - lo) / max(hi - lo, 1e-12) * size
            py = y0 + size - (b - lo) / max(hi - lo, 1e-12) * size
            color = "#16A34A" if record["pass_flag"] == "PASS" else "#DC2626"
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)
    image.save(path)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Place the completed teammate file at: {INPUT}")
    expected, actual = read_csv(PARETO), read_csv(INPUT)
    require_complete(actual)
    if {r["candidate_id"] for r in expected} != {r["candidate_id"] for r in actual}:
        raise ValueError("Candidate IDs do not exactly match the frozen six-candidate set.")
    expected_by_id = {r["candidate_id"]: r for r in expected}
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    invalid_numerical = False
    rows = []
    for observed in actual:
        reference = expected_by_id[observed["candidate_id"]]
        for key in INPUT_KEYS:
            a, b = float(observed[key]), float(reference[key])
            if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{observed['candidate_id']} input mismatch for {key}: {a} vs frozen {b}")
        quality_ok = str(observed["converged"]).strip().lower() in {"1", "true", "yes"}
        quality_ok &= float(observed["relative_residual"]) <= rules["numerical_quality"]["maximum_relative_residual"]
        quality_ok &= str(observed["nonnegative_fields"]).strip().lower() in {"1", "true", "yes"}
        invalid_numerical |= not quality_ok
        for target, (pred_key, lo_key, hi_key, model, kind) in TARGETS.items():
            predicted, truth = float(reference[pred_key]), float(observed[target])
            absolute = abs(predicted - truth)
            relative = absolute / max(abs(truth), 1e-12)
            if kind == "continuous":
                metric, value = "relative_error", relative
                target_limit = rules["continuous_relative_error"]["target"]
                acceptable = rules["continuous_relative_error"]["acceptable"]
                trigger = rules["continuous_relative_error"]["active_learning_trigger"]
            else:
                metric, value = "absolute_error", absolute
                target_limit = rules["threshold_absolute_error"]["target"]
                acceptable = rules["threshold_absolute_error"]["acceptable"]
                trigger = rules["threshold_absolute_error"]["active_learning_trigger"]
            status = "PASS" if value <= acceptable and quality_ok else "FAIL"
            action = "KEEP" if value <= acceptable else ("REVIEW" if value <= trigger else "ACTIVE_LEARNING")
            if not quality_ok:
                action = "INVALID_NUMERICAL_RESULT"
            lo = float(reference[lo_key]) if lo_key else ""
            hi = float(reference[hi_key]) if hi_key else ""
            inside = int(bool(lo_key) and truth >= float(lo) and (not hi_key or truth <= float(hi))) if lo_key else ""
            rows.append({
                "candidate_id": observed["candidate_id"], "selection_role": reference["selection_role"], "target": target,
                "frozen_model": model, "predicted": predicted, "v2_recalculated": truth,
                "absolute_error": absolute, "relative_error": relative, "decision_metric": metric,
                "decision_value": value, "target_limit": target_limit, "acceptable_limit": acceptable,
                "active_learning_trigger": trigger, "pass_flag": status, "action": action,
                "gp_lo95": lo, "gp_hi95": hi, "inside_gp_calibrated_interval": inside,
                "numerical_quality_ok": int(quality_ok), "grid_spacing_um": observed["grid_spacing_um"],
                "relative_residual": observed["relative_residual"], "config_hash": observed["config_hash"],
            })
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    write_csv(RES / "final_pareto_validation_metrics.csv", rows)
    summary = []
    for target in TARGETS:
        rr = [r for r in rows if r["target"] == target]
        summary.append({
            "target": target, "model": rr[0]["frozen_model"], "n": len(rr),
            "mae": float(np.mean([r["absolute_error"] for r in rr])),
            "median_absolute_error": float(np.median([r["absolute_error"] for r in rr])),
            "median_relative_error": float(np.median([r["relative_error"] for r in rr])),
            "pass_count": sum(r["pass_flag"] == "PASS" for r in rr),
            "active_learning_count": sum(r["action"] == "ACTIVE_LEARNING" for r in rr),
        })
    write_csv(RES / "final_pareto_validation_summary.csv", summary)
    if invalid_numerical:
        decision = "INVALID_NUMERICAL_VALIDATION"
    elif any(r["action"] == "ACTIVE_LEARNING" for r in rows):
        decision = "ACTIVE_LEARNING_AND_RETRAIN"
    elif any(r["action"] == "REVIEW" for r in rows):
        decision = "REVIEW_WITHOUT_RETRAINING"
    else:
        decision = "KEEP_FROZEN_MODEL"
    outcome = {
        "decision": decision,
        "valid_candidates": sum(all(r["numerical_quality_ok"] for r in rows if r["candidate_id"] == cid) for cid in expected_by_id),
        "metric_rows": len(rows),
        "failed_metric_rows": sum(r["pass_flag"] != "PASS" for r in rows),
        "active_learning_metric_rows": sum(r["action"] == "ACTIVE_LEARNING" for r in rows),
        "rules_version": rules["rules_version"],
        "data_leakage_control": "evaluated against frozen predictions before any retraining",
    }
    (RES / "final_pareto_validation_decision.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf-8")
    parity(FIG / "Fig_03_final_pareto_validation_parity.png", rows)
    report = f"""# 主动学习V2版最终Pareto候选复算报告

## 决策

`{decision}`

本报告使用已通过锁定确认集的286行代理预测，与新版6个Pareto候选的高分辨率V2结果比较。共{len(rows)}个“候选×输出”评价项，其中{sum(r['pass_flag'] != 'PASS' for r in rows)}项超过内部可接受线，{sum(r['action'] == 'ACTIVE_LEARNING' for r in rows)}项触发主动学习线。

在本报告生成前，新版Pareto复算点没有加入286行训练集。误差线仍来自最初冻结的`retrain_decision_rules.json`，属于计算质量控制规则，不是生物学阈值。
"""
    (ROOT / "GCOAM_主动学习V2版最终Pareto候选复算报告.md").write_text(report, encoding="utf-8")
    print(json.dumps(outcome, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
