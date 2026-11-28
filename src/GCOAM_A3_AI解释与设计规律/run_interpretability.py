#!/usr/bin/env python3
"""Generate reproducible interpretation tables and figures for the frozen 286-sample surrogate."""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
SUR = PROJECT / "outputs" / "GCOAM_代理模型训练_主动学习V2"
DATA_FILE = PROJECT / "outputs" / "GCOAM_外部验证与闭环更新" / "data" / "modeling_dataset_augmented_286.csv"
CONFIRM = PROJECT / "outputs" / "GCOAM_外部验证与闭环更新" / "results" / "locked_confirmation_summary.csv"
CONFIRM_V2 = PROJECT / "outputs" / "GCOAM_外部验证与闭环更新" / "data" / "active_learning_confirmation_results_LOCKED.csv"
CONFIRM_PRED_OLD = PROJECT / "outputs" / "GCOAM_外部验证与闭环更新" / "results" / "confirmation_predictions_original256.csv"
CONFIRM_PRED_NEW = PROJECT / "outputs" / "GCOAM_外部验证与闭环更新" / "results" / "confirmation_predictions_updated286.csv"
V2_CANDIDATES = PROJECT / "outputs" / "GCOAM_Pareto候选V2复算_主动学习V2" / "results" / "pareto_v2_nominal_results.csv"
OUT_DATA = ROOT / "data"
OUT_FIG = ROOT / "figures"

# The optimizer used XGBoost for coverage because it had lower CV MAE and lower
# locked-confirmation MAE than RF, despite RF's narrowly higher CV R2.
DEPLOYED = {
    "H_AUC_mean_mM_h": "Gaussian_process",
    "H_AUC_max_mM_h": "Gaussian_process",
    "H_relative50_coverage": "XGBoost",
    "O2_mean_after_mM": "Gaussian_process",
    "hypoxia_relief_points": "XGBoost",
    "glucose_at_carrier_mM": "Gaussian_process",
}

TARGET_LABELS = {
    "H_AUC_mean_mM_h": "H2O2 mean AUC",
    "H_AUC_max_mM_h": "H2O2 max AUC",
    "H_relative50_coverage": "Relative coverage",
    "O2_mean_after_mM": "O2-related output",
    "hypoxia_relief_points": "Hypoxia relief",
    "glucose_at_carrier_mM": "Carrier glucose",
}
FEATURE_LABELS = {
    "biofilm_thickness_um": "Biofilm thickness",
    "carrier_depth_fraction": "Carrier depth",
    "effective_source_multiplier": "Effective source",
    "H2O2_diffusion_ratio": "H2O2 diffusion",
    "O2_diffusion_ratio": "O2 diffusion",
    "glucose_diffusion_ratio": "Glucose diffusion",
    "H2O2_decay_s_1": "H2O2 decay",
    "O2_consumption_s_1": "O2 consumption",
    "glucose_consumption_s_1": "Glucose consumption",
    "GOx_activity_multiplier": "GOx activity",
}


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_runtime():
    sys.path.insert(0, str(PROJECT / "work" / "xgb_runtime3"))
    sys.path.insert(0, str(SUR))
    import xgboost as xgb
    from train_surrogates import inverse_y, kernel, predict_forest
    return xgb, inverse_y, kernel, predict_forest


def locked_deployed_metrics():
    truth = read_rows(CONFIRM_V2)
    suffix = {"Gaussian_process": "gp", "Random_forest": "rf", "XGBoost": "xgb"}
    out = {}
    for version, path in (("original_256", CONFIRM_PRED_OLD), ("updated_286", CONFIRM_PRED_NEW)):
        pred = read_rows(path)
        for target, model in DEPLOYED.items():
            key = f"{target}_{suffix[model]}"
            errors, passes = [], 0
            for p, t in zip(pred, truth):
                pv, tv = float(p[key]), float(t[target])
                ae = abs(pv - tv); errors.append(ae)
                metric = ae if target in {"H_relative50_coverage", "hypoxia_relief_points"} else ae / max(abs(tv), 1e-12)
                passes += int(metric <= 0.10)
            out[(version, target)] = {"mae": float(np.mean(errors)), "pass_count": passes}
    return out


class Predictor:
    def __init__(self):
        self.xgb, self.inverse_y, self.kernel, self.predict_forest = load_runtime()
        self.prep = json.loads((SUR / "models" / "preprocessing.json").read_text(encoding="utf-8"))
        self.inputs = self.prep["inputs"]
        self.targets = self.prep["targets"]
        self.models = {}
        for target in self.targets:
            kind = DEPLOYED[target]
            if kind == "Gaussian_process":
                self.models[target] = np.load(SUR / "models" / f"gp_{target}.npz")
            elif kind == "Random_forest":
                with gzip.open(SUR / "models" / f"random_forest_{target}.json.gz", "rt", encoding="utf-8") as f:
                    self.models[target] = json.load(f)
            else:
                booster = self.xgb.Booster()
                booster.load_model(SUR / "models" / f"xgboost_{target}.json")
                self.models[target] = booster

    def transform_x(self, x_raw):
        x = np.asarray(x_raw, dtype=float).copy()
        for j, name in enumerate(self.inputs):
            if name in self.prep["log10_inputs"]:
                x[:, j] = np.log10(x[:, j])
        return (x - np.asarray(self.prep["x_mean"])) / np.asarray(self.prep["x_std"])

    def predict(self, target, x_raw):
        x = self.transform_x(x_raw)
        j = self.targets.index(target)
        kind = DEPLOYED[target]
        model = self.models[target]
        if kind == "Gaussian_process":
            ks = self.kernel(model["X_train"], x, model["ell"], float(model["signal"].item()))
            z = ks.T @ model["alpha"]
        elif kind == "Random_forest":
            z = self.predict_forest(model, x)[:, 0]
        else:
            z = model.predict(self.xgb.DMatrix(x))
        z = z * self.prep["z_std"][j] + self.prep["z_mean"][j]
        return self.inverse_y(np.asarray(z), self.prep["target_transforms"][target])


def build_performance_summary():
    cv = read_rows(SUR / "results" / "cross_validation_metrics.csv")
    conf_map = locked_deployed_metrics()
    rows = []
    for r in cv:
        target, model = r["target"], r["model"]
        updated = conf_map.get(("updated_286", target), {})
        original = conf_map.get(("original_256", target), {})
        rows.append({
            "target": target,
            "model": model,
            "deployed_for_interpretation": int(model == DEPLOYED[target]),
            "cv_r2": r["r2"],
            "cv_rmse": r["rmse"],
            "cv_mae": r["mae"],
            "cv_median_ae": r["median_ae"],
            "locked_confirmation_mae_original256": original.get("mae", "") if model == DEPLOYED[target] else "",
            "locked_confirmation_mae_updated286": updated.get("mae", "") if model == DEPLOYED[target] else "",
            "locked_confirmation_pass_updated286": updated.get("pass_count", "") if model == DEPLOYED[target] else "",
        })
    write_rows(OUT_DATA / "model_performance_summary.csv", rows)


def build_importance():
    raw = read_rows(SUR / "results" / "feature_importance.csv")
    model_key = {"Gaussian_process": "GP_inverse_lengthscale", "Random_forest": "RF_impurity", "XGBoost": "XGBoost_gain"}
    selected = []
    for r in raw:
        if r["model"] == model_key[DEPLOYED[r["target"]]]:
            selected.append({**r, "deployed_model": DEPLOYED[r["target"]]})
    for target in DEPLOYED:
        subset = [r for r in selected if r["target"] == target]
        total = sum(float(r["importance"]) for r in subset)
        ordered = sorted(subset, key=lambda r: float(r["importance"]), reverse=True)
        for rank, r in enumerate(ordered, 1):
            r["importance_normalized"] = float(r["importance"]) / total if total else 0.0
            r["rank_within_target"] = rank
    selected = sorted(selected, key=lambda r: (list(DEPLOYED).index(r["target"]), int(r["rank_within_target"])))
    write_rows(OUT_DATA / "feature_importance_all_targets.csv", selected)
    return selected


def make_grids(x_raw, inputs):
    grids = {}
    log_inputs = {"effective_source_multiplier", "H2O2_decay_s_1", "O2_consumption_s_1", "glucose_consumption_s_1"}
    for j, name in enumerate(inputs):
        lo, hi = np.quantile(x_raw[:, j], [0.05, 0.95])
        grids[name] = np.geomspace(lo, hi, 31) if name in log_inputs else np.linspace(lo, hi, 31)
    return grids


def build_pdp(pred, x_raw, grids):
    # Deterministic 96-row background spread across the frozen dataset.
    idx = np.linspace(0, len(x_raw) - 1, 96, dtype=int)
    background = x_raw[idx]
    rows = []
    for target in pred.targets:
        for j, feature in enumerate(pred.inputs):
            for value in grids[feature]:
                x = background.copy()
                x[:, j] = value
                y = pred.predict(target, x)
                rows.append({
                    "target": target,
                    "deployed_model": DEPLOYED[target],
                    "feature": feature,
                    "grid_value": float(value),
                    "prediction_mean": float(np.mean(y)),
                    "prediction_p10": float(np.quantile(y, 0.10)),
                    "prediction_p90": float(np.quantile(y, 0.90)),
                    "background_n": len(background),
                    "method": "partial_dependence_5th_to_95th_training_percentile",
                })
    write_rows(OUT_DATA / "partial_dependence_all.csv", rows)
    return rows


def build_surfaces(pred, x_raw, grids):
    specs = [
        ("effective_source_multiplier", "H2O2_decay_s_1", "H_AUC_mean_mM_h"),
        ("biofilm_thickness_um", "carrier_depth_fraction", "H_relative50_coverage"),
        ("GOx_activity_multiplier", "O2_consumption_s_1", "hypoxia_relief_points"),
        ("H2O2_diffusion_ratio", "effective_source_multiplier", "H_AUC_max_mM_h"),
    ]
    background = x_raw[np.linspace(0, len(x_raw) - 1, 48, dtype=int)]
    rows = []
    for x_name, y_name, target in specs:
        xi, yi = pred.inputs.index(x_name), pred.inputs.index(y_name)
        for xv in grids[x_name]:
            for yv in grids[y_name]:
                x = background.copy()
                x[:, xi] = xv
                x[:, yi] = yv
                vals = pred.predict(target, x)
                rows.append({
                    "target": target,
                    "deployed_model": DEPLOYED[target],
                    "x_feature": x_name,
                    "y_feature": y_name,
                    "x_value": float(xv),
                    "y_value": float(yv),
                    "prediction_mean": float(np.mean(vals)),
                    "background_n": len(background),
                    "method": "two_feature_partial_dependence",
                })
    write_rows(OUT_DATA / "response_surface_data.csv", rows)
    return rows


def style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def fig_active_learning():
    metrics = locked_deployed_metrics()
    old = {t: metrics[("original_256", t)]["mae"] for t in DEPLOYED}
    new = {t: metrics[("updated_286", t)]["mae"] for t in DEPLOYED}
    targets = list(DEPLOYED)
    improvement = [100 * (old[t] - new[t]) / old[t] for t in targets]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    bars = ax.bar(range(len(targets)), improvement, color=["#2A9D8F" if v >= 0 else "#E76F51" for v in improvement])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Locked-confirmation MAE reduction (%)")
    ax.set_xticks(range(len(targets)), [TARGET_LABELS[t] for t in targets], rotation=20, ha="right")
    ax.set_title("Active learning improved all six locked-confirmation outputs")
    for b, v in zip(bars, improvement):
        ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(OUT_FIG / "Fig_01_主动学习前后误差.png", bbox_inches="tight"); plt.close(fig)


def fig_importance(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    for ax, target in zip(axes.flat, DEPLOYED):
        sub = sorted([r for r in rows if r["target"] == target], key=lambda r: float(r["importance_normalized"]))[-5:]
        ax.barh([FEATURE_LABELS[r["feature"]] for r in sub], [float(r["importance_normalized"]) for r in sub], color="#457B9D")
        ax.set_title(f"{TARGET_LABELS[target]}\n{DEPLOYED[target]}")
        ax.set_xlabel("Normalized importance")
    fig.suptitle("Top five influential inputs for each deployed surrogate", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT_FIG / "Fig_02_六输出参数重要性.png", bbox_inches="tight"); plt.close(fig)


def fig_pdp(rows):
    specs = [
        ("effective_source_multiplier", "H_AUC_mean_mM_h"),
        ("effective_source_multiplier", "O2_mean_after_mM"),
        ("O2_consumption_s_1", "hypoxia_relief_points"),
        ("biofilm_thickness_um", "glucose_at_carrier_mM"),
        ("H2O2_decay_s_1", "H_AUC_mean_mM_h"),
        ("carrier_depth_fraction", "H_relative50_coverage"),
    ]
    log_features = {"effective_source_multiplier", "H2O2_decay_s_1", "O2_consumption_s_1", "glucose_consumption_s_1"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (feature, target) in zip(axes.flat, specs):
        sub = [r for r in rows if r["feature"] == feature and r["target"] == target]
        x = np.array([float(r["grid_value"]) for r in sub]); y = np.array([float(r["prediction_mean"]) for r in sub])
        lo = np.array([float(r["prediction_p10"]) for r in sub]); hi = np.array([float(r["prediction_p90"]) for r in sub])
        ax.plot(x, y, color="#1D3557", lw=2); ax.fill_between(x, lo, hi, color="#A8DADC", alpha=.45)
        if feature in log_features: ax.set_xscale("log")
        ax.set_xlabel(FEATURE_LABELS[feature]); ax.set_ylabel(TARGET_LABELS[target]); ax.grid(alpha=.2)
    fig.suptitle("Partial dependence across the frozen 286-sample design space", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT_FIG / "Fig_03_单变量依赖.png", bbox_inches="tight"); plt.close(fig)


def fig_surfaces(rows):
    specs = []
    for r in rows:
        key = (r["x_feature"], r["y_feature"], r["target"])
        if key not in specs: specs.append(key)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (xf, yf, target) in zip(axes.flat, specs):
        sub = [r for r in rows if (r["x_feature"], r["y_feature"], r["target"]) == (xf, yf, target)]
        xs = sorted({float(r["x_value"]) for r in sub}); ys = sorted({float(r["y_value"]) for r in sub})
        zmap = {(float(r["x_value"]), float(r["y_value"])): float(r["prediction_mean"]) for r in sub}
        z = np.array([[zmap[(x, y)] for x in xs] for y in ys])
        mesh = ax.pcolormesh(xs, ys, z, shading="auto", cmap="viridis")
        if xf in {"effective_source_multiplier", "H2O2_decay_s_1", "O2_consumption_s_1"}: ax.set_xscale("log")
        if yf in {"effective_source_multiplier", "H2O2_decay_s_1", "O2_consumption_s_1"}: ax.set_yscale("log")
        ax.set_xlabel(FEATURE_LABELS[xf]); ax.set_ylabel(FEATURE_LABELS[yf]); ax.set_title(TARGET_LABELS[target])
        fig.colorbar(mesh, ax=ax, label="Mean prediction")
    fig.suptitle("Two-input partial-dependence response surfaces", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT_FIG / "Fig_04_二维响应面.png", bbox_inches="tight"); plt.close(fig)


def fig_bal():
    rows = read_rows(V2_CANDIDATES)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    colors = {"BAL-01": "#E63946", "EFF-02": "#264653", "OXY-04": "#2A9D8F", "COV-03": "#457B9D", "UNI-06": "#F4A261", "LOW-05": "#9E9E9E"}
    for r in rows:
        cid = r["candidate_id"]; source = float(r["effective_source_multiplier"])
        axes[0].scatter(source, float(r["H_AUC_mean_mM_h"]), s=90 if cid == "BAL-01" else 55, color=colors[cid], edgecolor="black", lw=.4)
        axes[1].scatter(source, float(r["hypoxia_relief_points"]), s=90 if cid == "BAL-01" else 55, color=colors[cid], edgecolor="black", lw=.4)
        axes[0].annotate(cid, (source, float(r["H_AUC_mean_mM_h"])), xytext=(4,4), textcoords="offset points")
        axes[1].annotate(cid, (source, float(r["hypoxia_relief_points"])), xytext=(4,4), textcoords="offset points")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Effective source multiplier"); ax.grid(alpha=.2)
    axes[0].set_ylabel("V2 H2O2 mean AUC"); axes[1].set_ylabel("V2 hypoxia-relief fraction")
    axes[0].set_title("Exposure benefit versus source burden"); axes[1].set_title("Hypoxia relief versus source burden")
    fig.suptitle("BAL-01 is the low-burden compromise, not the single-objective maximum", fontsize=13)
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(OUT_FIG / "Fig_05_BAL设计解释.png", bbox_inches="tight"); plt.close(fig)


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True); OUT_FIG.mkdir(parents=True, exist_ok=True); style()
    build_performance_summary()
    importance = build_importance()
    pred = Predictor()
    dataset = read_rows(DATA_FILE)
    x_raw = np.array([[float(r[k]) for k in pred.inputs] for r in dataset])
    grids = make_grids(x_raw, pred.inputs)
    pdp = build_pdp(pred, x_raw, grids)
    surfaces = build_surfaces(pred, x_raw, grids)
    fig_active_learning(); fig_importance(importance); fig_pdp(pdp); fig_surfaces(surfaces); fig_bal()
    manifest = {
        "analysis": "GCOAM A3 AI interpretation and design rules",
        "training_rows": len(dataset),
        "pdp_background_rows": 96,
        "surface_background_rows": 48,
        "grid_points_per_feature": 31,
        "deployed_models": DEPLOYED,
        "important_limitation": "Partial dependence describes surrogate associations within the sampled range, not causal biological effects.",
    }
    (OUT_DATA / "interpretability_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status":"complete", "pdp_rows":len(pdp), "surface_rows":len(surfaces), "figures":5}, ensure_ascii=False))


if __name__ == "__main__":
    main()
