from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def f(row, key):
    value = (row.get(key) or "").strip()
    return None if value == "" else float(value)


def b(row, key):
    return str(row.get(key, "")).strip().lower() in {"1", "true", "yes", "y"}


def score_row(row: dict, cfg: dict) -> dict:
    wet = cfg["wet_lab_constraints"]
    eng = cfg["engineering_constraints"]
    in_domain = b(row, "inside_applicability_domain")
    o2 = f(row, "o2_lower95_mM")
    glucose = f(row, "glucose_lower95_mM")
    viability = f(row, "viability_lower_pct")
    hemo_upper = f(row, "hemolysis_upper_pct")
    hemo_bound = (row.get("hemolysis_source_bound") or "").strip()

    c_domain = in_domain if eng["inside_applicability_domain_required"] else True
    c_o2 = o2 is not None and o2 >= eng["o2_lower95_min_mM"]
    c_glucose = glucose is not None and glucose >= eng["glucose_lower95_min_mM"]
    engineering_pass = c_domain and c_o2 and c_glucose

    c_viability = viability is not None and viability >= wet["cell_viability_lower_min_pct"]
    # Support both a reported strict bound and a directly measured mean without treating the gate as an observation.
    c_hemolysis = hemo_upper is not None and ((hemo_bound == "<" and hemo_upper <= wet["hemolysis_upper_max_pct"]) or (hemo_bound != "<" and hemo_upper < wet["hemolysis_upper_max_pct"]))
    wet_platform_pass = c_viability and c_hemolysis

    evidence_items = [
        viability is not None,
        hemo_upper is not None,
        f(row, "apoptosis_pct") is not None,
        b(row, "histology_no_abnormality"),
        b(row, "ros_quantitatively_bounded"),
    ]
    coverage = 100.0 * sum(evidence_items) / len(evidence_items)

    if not engineering_pass:
        status = "计算约束不通过/警戒"
    elif not wet_platform_pass:
        status = "平台湿实验门槛不通过"
    else:
        status = "计算约束通过；平台安全支持；候选仍需湿实验确认"

    failed = []
    if not c_domain: failed.append("适用域")
    if not c_o2: failed.append("O2_95%下界")
    if not c_glucose: failed.append("葡萄糖_95%下界")
    if not c_viability: failed.append("细胞活力")
    if not c_hemolysis: failed.append("溶血")

    return {
        **row,
        "pass_applicability_domain": int(c_domain),
        "pass_o2_engineering_gate": int(c_o2),
        "pass_glucose_engineering_gate": int(c_glucose),
        "engineering_constraint_pass": int(engineering_pass),
        "pass_viability_platform_gate": int(c_viability),
        "pass_hemolysis_platform_gate": int(c_hemolysis),
        "wet_platform_evidence_pass": int(wet_platform_pass),
        "safety_evidence_coverage_pct": f"{coverage:.1f}",
        "failed_constraints": ";".join(failed),
        "integrated_status": status,
    }


def run(input_path: Path, output_path: Path, config_path: Path = HERE / "config.json"):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    with input_path.open("r", encoding="utf-8-sig", newline="") as fobj:
        rows = list(csv.DictReader(fobj))
    results = [score_row(row, cfg) for row in rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "candidate_inputs.csv")
    parser.add_argument("--output", type=Path, default=HERE / "safety_screen_results.csv")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    run(args.input, args.output, args.config)
