#!/usr/bin/env python3
"""Add a leakage-controlled XGBoost benchmark to the existing GP/RF study."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xgboost as xgb
from PIL import Image, ImageDraw

from train_surrogates import (
    folds,
    inverse_y,
    metrics,
    read_data,
    standardize_train_test,
    transform_y,
    write_csv,
)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
FIG = ROOT / "figures"


def candidates():
    """Small-sample conservative search space; all choices are made inside training data."""
    return [
        {"max_depth": 2, "eta": 0.03, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 1.0},
        {"max_depth": 2, "eta": 0.06, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 1.0},
        {"max_depth": 3, "eta": 0.03, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 1.0},
        {"max_depth": 3, "eta": 0.06, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 1.0},
        {"max_depth": 4, "eta": 0.03, "subsample": 0.80, "colsample_bytree": 0.90, "reg_lambda": 3.0},
        {"max_depth": 4, "eta": 0.06, "subsample": 0.80, "colsample_bytree": 0.90, "reg_lambda": 3.0},
        {"max_depth": 3, "eta": 0.04, "subsample": 1.00, "colsample_bytree": 1.00, "reg_lambda": 5.0},
        {"max_depth": 2, "eta": 0.08, "subsample": 1.00, "colsample_bytree": 1.00, "reg_lambda": 3.0},
    ]


def full_params(choice, seed):
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "max_depth": choice["max_depth"],
        "eta": choice["eta"],
        "subsample": choice["subsample"],
        "colsample_bytree": choice["colsample_bytree"],
        "min_child_weight": 3.0,
        "reg_alpha": 0.0,
        "reg_lambda": choice["reg_lambda"],
        "seed": int(seed),
        "nthread": 4,
        "verbosity": 0,
    }


def tune_inside_training(X, y, seed):
    """Deterministic 80/20 inner holdout; outer test data never enter tuning."""
    inner = folds(len(X), 5, seed)[0]
    itr, iva = inner
    dtr = xgb.DMatrix(X[itr], label=y[itr])
    dva = xgb.DMatrix(X[iva], label=y[iva])
    best = None
    for cid, choice in enumerate(candidates()):
        booster = xgb.train(
            full_params(choice, seed + cid),
            dtr,
            num_boost_round=700,
            evals=[(dva, "validation")],
            early_stopping_rounds=45,
            verbose_eval=False,
        )
        record = {
            "candidate_id": cid,
            "choice": choice,
            "best_iteration": int(booster.best_iteration) + 1,
            "inner_rmse": float(booster.best_score),
        }
        if best is None or record["inner_rmse"] < best["inner_rmse"]:
            best = record
    return best


def importance_vector(booster, n_features):
    raw = booster.get_score(importance_type="gain")
    vals = np.array([float(raw.get(f"f{i}", 0.0)) for i in range(n_features)])
    return vals / max(float(vals.sum()), 1e-30)


def three_model_plot(path, rows, target_specs):
    targets = list(target_specs)
    width, cell, row_h = 1680, 330, 410
    image = Image.new("RGB", (width, row_h * len(targets)), "white")
    draw = ImageDraw.Draw(image)
    panels = [("GP", "gp_pred", "#2563EB"), ("RF", "rf_pred", "#DC2626"), ("XGBoost", "xgb_pred", "#059669")]
    for i, target in enumerate(targets):
        rr = [r for r in rows if r["target"] == target]
        spec = target_specs[target]
        actual = np.array([float(r["actual"]) for r in rr])
        actual_t = transform_y(actual, spec)
        for j, (name, key, color) in enumerate(panels):
            pred = np.array([float(r[key]) for r in rr])
            pred_t = transform_y(pred, spec)
            m = metrics(actual, pred)
            x0, y0 = 80 + j * 535, 42 + i * row_h
            lo, hi = min(actual_t.min(), pred_t.min()), max(actual_t.max(), pred_t.max())
            draw.text((x0, y0 - 28), f"{target} | {name} | R2={m['r2']:.3f}", fill="#111827")
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), outline="#111827", width=2)
            draw.line((x0, y0 + cell, x0 + cell, y0), fill="#6B7280", width=2)
            for a, p in zip(actual_t, pred_t):
                px = x0 + (a - lo) / max(hi - lo, 1e-12) * cell
                py = y0 + cell - (p - lo) / max(hi - lo, 1e-12) * cell
                draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
    image.save(path)


def xgb_importance_plot(path, importance_rows, inputs, targets):
    width, height = 310 + 105 * len(inputs), 100 + 62 * len(targets) + 145
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 12), "XGBoost gain importance (normalized within each output)", fill="#111827")
    for j in range(len(inputs)):
        draw.text((330 + j * 105, 42), str(j + 1), fill="#111827")
    for i, target in enumerate(targets):
        y = 68 + i * 62
        draw.text((8, y + 18), target[:28], fill="#111827")
        vals = [next(float(r["importance"]) for r in importance_rows if r["target"] == target and r["feature"] == f) for f in inputs]
        maximum = max(vals)
        for j, value in enumerate(vals):
            q = value / max(maximum, 1e-30)
            color = (int(235 * (1 - q)), int(248 - 85 * q), int(255 - 130 * q))
            draw.rectangle((305 + j * 105, y, 404 + j * 105, y + 49), fill=color)
            draw.text((323 + j * 105, y + 17), f"{value:.2f}", fill="#111827")
    legend_y = 78 + 62 * len(targets)
    for j, name in enumerate(inputs):
        col, row = j // 5, j % 5
        draw.text((20 + col * 650, legend_y + row * 24), f"{j + 1}. {name}", fill="#374151")
    image.save(path)


def main():
    cfg = json.loads((ROOT / "training_config.json").read_text(encoding="utf-8"))
    ids, Xraw, Yraw, _ = read_data(cfg)
    targets = list(cfg["targets"])
    split = folds(len(Xraw), cfg["cross_validation"]["folds"], cfg["random_seed"])
    predictions = {}
    selections = defaultdict(list)
    fold_importance = {t: np.zeros(Xraw.shape[1]) for t in targets}

    for fold_number, (tr, te) in enumerate(split, 1):
        Xtr, Xte, _, _ = standardize_train_test(Xraw[tr], Xraw[te])
        for j, target in enumerate(targets):
            spec = cfg["targets"][target]
            ztr = transform_y(Yraw[tr, j], spec)
            zmean = float(ztr.mean())
            zstd = float(ztr.std()) if float(ztr.std()) >= 1e-12 else 1.0
            ztrain = (ztr - zmean) / zstd
            seed = cfg["random_seed"] + fold_number * 1000 + j * 31
            selected = tune_inside_training(Xtr, ztrain, seed)
            selections[target].append(selected)
            booster = xgb.train(
                full_params(selected["choice"], seed),
                xgb.DMatrix(Xtr, label=ztrain),
                num_boost_round=selected["best_iteration"],
                verbose_eval=False,
            )
            pz = booster.predict(xgb.DMatrix(Xte)) * zstd + zmean
            pred = inverse_y(pz, spec)
            fold_importance[target] += importance_vector(booster, Xraw.shape[1])
            for local, idx in enumerate(te):
                predictions[(ids[idx], target)] = float(pred[local])
        print(f"completed XGBoost fold {fold_number}/{len(split)}", flush=True)

    pred_path = RES / "cross_validated_predictions.csv"
    with pred_path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["xgb_pred"] = predictions[(row["sample_id"], row["target"])]
    write_csv(pred_path, rows)

    metric_path = RES / "cross_validation_metrics.csv"
    with metric_path.open(encoding="utf-8-sig") as handle:
        metric_rows = [r for r in csv.DictReader(handle) if r["model"] != "XGBoost"]
    for target in targets:
        rr = [r for r in rows if r["target"] == target]
        y = np.array([float(r["actual"]) for r in rr])
        p = np.array([float(r["xgb_pred"]) for r in rr])
        m = metrics(y, p)
        mt = metrics(transform_y(y, cfg["targets"][target]), transform_y(p, cfg["targets"][target]))
        metric_rows.append({
            "target": target,
            "model": "XGBoost",
            **m,
            "r2_transformed": mt["r2"],
            "rmse_transformed": mt["rmse"],
            "coverage_95": "",
        })
    write_csv(metric_path, metric_rows)
    selection_records = []
    for target in targets:
        available = [r for r in metric_rows if r["target"] == target]
        best = max(available, key=lambda r: float(r["r2"]))
        selection_records.append({
            "target": target,
            "recommended_model": best["model"],
            "cross_validated_r2": float(best["r2"]),
            "cross_validated_rmse": float(best["rmse"]),
            "selection_rule": "highest five-fold out-of-fold R2; verify final optimization candidates with V2 simulator",
        })
    write_csv(RES / "model_selection.csv", selection_records)
    (MODELS / "model_selection.json").write_text(
        json.dumps({r["target"]: r["recommended_model"] for r in selection_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    importance_path = RES / "feature_importance.csv"
    with importance_path.open(encoding="utf-8-sig") as handle:
        importance_rows = [r for r in csv.DictReader(handle) if r["model"] != "XGBoost_gain"]
    xgb_importance = []
    for target in targets:
        vals = fold_importance[target] / len(split)
        vals = vals / max(float(vals.sum()), 1e-30)
        for feature, value in zip(cfg["inputs"], vals):
            record = {"target": target, "model": "XGBoost_gain", "feature": feature, "importance": float(value)}
            importance_rows.append(record)
            xgb_importance.append(record)
    write_csv(importance_path, importance_rows)

    # Choose final settings using only the independently selected outer-training choices.
    final_settings = {}
    Xmean = Xraw.mean(0)
    Xstd = np.where(Xraw.std(0) < 1e-12, 1, Xraw.std(0))
    X = (Xraw - Xmean) / Xstd
    for j, target in enumerate(targets):
        chosen = selections[target]
        ids_chosen = [item["candidate_id"] for item in chosen]
        candidate_id = Counter(ids_chosen).most_common(1)[0][0]
        rounds = int(round(np.median([item["best_iteration"] for item in chosen if item["candidate_id"] == candidate_id])))
        choice = candidates()[candidate_id]
        spec = cfg["targets"][target]
        z = transform_y(Yraw[:, j], spec)
        zmean, zstd = float(z.mean()), float(z.std()) if float(z.std()) >= 1e-12 else 1.0
        booster = xgb.train(
            full_params(choice, cfg["random_seed"] + 9000 + j),
            xgb.DMatrix(X, label=(z - zmean) / zstd),
            num_boost_round=rounds,
            verbose_eval=False,
        )
        booster.save_model(MODELS / f"xgboost_{target}.json")
        final_settings[target] = {
            "candidate_id": candidate_id,
            "num_boost_round": rounds,
            "parameters": choice,
            "outer_fold_selections": chosen,
        }
    (MODELS / "xgboost_hyperparameters.json").write_text(json.dumps(final_settings, ensure_ascii=False, indent=2), encoding="utf-8")
    tuning_rows = []
    for target in targets:
        for fold_number, selected in enumerate(selections[target], 1):
            tuning_rows.append({
                "target": target,
                "outer_fold": fold_number,
                "selected_candidate_id": selected["candidate_id"],
                "best_iteration": selected["best_iteration"],
                "inner_validation_rmse": selected["inner_rmse"],
                **selected["choice"],
            })
    write_csv(RES / "xgboost_tuning_selections.csv", tuning_rows)

    three_model_plot(FIG / "Fig_03_three_model_cross_validated_parity.png", rows, cfg["targets"])
    xgb_importance_plot(FIG / "Fig_04_xgboost_feature_importance.png", xgb_importance, cfg["inputs"], targets)

    log = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "xgboost_version": xgb.__version__,
        "samples": len(Xraw),
        "outer_folds": len(split),
        "inner_tuning": "deterministic 80/20 split inside each outer training fold",
        "candidate_count": len(candidates()),
        "targets": len(targets),
        "final_models": len(targets),
    }
    (RES / "xgboost_training_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
