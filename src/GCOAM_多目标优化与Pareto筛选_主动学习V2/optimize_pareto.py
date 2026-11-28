#!/usr/bin/env python3
"""Reproducible constrained NSGA-II over the validated GCO@AM mixed surrogates."""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SUR = ROOT.parent / "GCOAM_代理模型训练_主动学习V2"
DATA = ROOT.parent / "GCOAM_外部验证与闭环更新" / "data" / "modeling_dataset_augmented_286.csv"
RES = ROOT / "results"
FIG = ROOT / "figures"
sys.path.insert(0, str(SUR))
from train_surrogates import inverse_y, kernel, nearest_distance, predict_forest, write_csv  # noqa: E402


class JsonXGBoost:
    """Minimal, auditable predictor for XGBoost's saved JSON regression trees."""
    def __init__(self, path):
        learner = json.loads(Path(path).read_text(encoding="utf-8"))["learner"]
        self.base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
        self.trees = learner["gradient_booster"]["model"]["trees"]

    def predict(self, X):
        # DMatrix evaluates tree thresholds in float32; matching that precision
        # is essential for points that sit exactly on histogram split values.
        X = np.asarray(X, dtype=np.float32)
        out = np.full(len(X), self.base_score, dtype=float)
        for tree in self.trees:
            left = np.asarray(tree["left_children"], int)
            right = np.asarray(tree["right_children"], int)
            feature = np.asarray(tree["split_indices"], int)
            condition = np.asarray(tree["split_conditions"], float)
            node = np.zeros(len(X), dtype=int)
            while True:
                active = left[node] >= 0
                if not np.any(active):
                    break
                rows = np.where(active)[0]
                current = node[rows]
                go_left = X[rows, feature[current]] < condition[current]
                node[rows] = np.where(go_left, left[current], right[current])
            out += condition[node]
        return out


class MixedSurrogate:
    def __init__(self):
        models = SUR / "models"
        self.models = models
        self.prep = json.loads((models / "preprocessing.json").read_text(encoding="utf-8"))
        self.cal = json.loads((models / "gp_uncertainty_calibration.json").read_text(encoding="utf-8"))
        self.ad = json.loads((models / "applicability_domain.json").read_text(encoding="utf-8"))
        self.gp = {t: np.load(models / f"gp_{t}.npz") for t in self.prep["targets"]}
        self.xgb = {}
        for t in ["H_relative50_coverage", "hypoxia_relief_points"]:
            self.xgb[t] = JsonXGBoost(models / f"xgboost_{t}.json")

    def transform_x(self, X):
        A = np.asarray(X, dtype=float).copy()
        for j, key in enumerate(self.prep["inputs"]):
            if key in self.prep["log10_inputs"]:
                A[:, j] = np.log10(A[:, j])
        return (A - np.array(self.prep["x_mean"])) / np.array(self.prep["x_std"])

    def gp_predict(self, target, Xs):
        j = self.prep["targets"].index(target)
        z = self.gp[target]
        Ks = kernel(z["X_train"], Xs, z["ell"], float(z["signal"].item()))
        mean_s = Ks.T @ z["alpha"]
        v = np.linalg.solve(z["L"], Ks)
        sd_s = np.sqrt(np.maximum(float(z["signal"].item()) ** 2 + float(z["noise"].item()) ** 2 - (v * v).sum(0), 1e-12))
        mean = mean_s * self.prep["z_std"][j] + self.prep["z_mean"][j]
        sd = sd_s * self.prep["z_std"][j]
        spec = self.prep["target_transforms"][target]
        q = self.cal[target]
        return inverse_y(mean, spec), inverse_y(mean - q * sd, spec), inverse_y(mean + q * sd, spec), mean

    def predict(self, X):
        Xs = self.transform_x(X)
        out = {"X_standardized": Xs, "ad_distance": nearest_distance(self.gp[self.prep["targets"][0]]["X_train"], Xs)}
        transformed_gp = {}
        for target in self.prep["targets"]:
            mean, lo, hi, transformed = self.gp_predict(target, Xs)
            out[f"{target}_gp"] = mean
            out[f"{target}_gp_lo95"] = lo
            out[f"{target}_gp_hi95"] = hi
            transformed_gp[target] = transformed
        for target, booster in self.xgb.items():
            j = self.prep["targets"].index(target)
            z = booster.predict(Xs) * self.prep["z_std"][j] + self.prep["z_mean"][j]
            out[f"{target}_xgb"] = inverse_y(z, self.prep["target_transforms"][target])
        return out


def decode(U, cfg, names):
    X = np.empty_like(U)
    for j, name in enumerate(names):
        spec = cfg["decision_bounds"][name]
        lo, hi = float(spec["min"]), float(spec["max"])
        if spec["scale"] == "log10":
            X[:, j] = 10 ** (math.log10(lo) + U[:, j] * (math.log10(hi) - math.log10(lo)))
        else:
            X[:, j] = lo + U[:, j] * (hi - lo)
    return X


def encode(X, cfg, names):
    U = np.empty_like(X)
    for j, name in enumerate(names):
        spec = cfg["decision_bounds"][name]
        lo, hi = float(spec["min"]), float(spec["max"])
        if spec["scale"] == "log10":
            U[:, j] = (np.log10(X[:, j]) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        else:
            U[:, j] = (X[:, j] - lo) / (hi - lo)
    return np.clip(U, 0, 1)


def evaluate(U, cfg, names, surrogate):
    X = decode(U, cfg, names)
    p = surrogate.predict(X)
    hmean = p["H_AUC_mean_mM_h_gp"]
    hmax = p["H_AUC_max_mM_h_gp"]
    coverage = p["H_relative50_coverage_xgb"]
    hypoxia = p["hypoxia_relief_points_xgb"]
    ratio = hmax / np.maximum(hmean, 1e-12)
    def anchored(value, low, high, log=False):
        value = np.log10(np.maximum(value, 1e-12)) if log else value
        low, high = (math.log10(low), math.log10(high)) if log else (low, high)
        return np.clip((value - low) / (high - low), 0, 1)
    h_score = anchored(hmean, 0.000110151, 0.0525568, log=True)
    coverage_score = anchored(coverage, 0.0677054, 0.858316)
    oxygen_score = .65 * anchored(hypoxia, 0.0, 0.569469) + .35 * anchored(p["O2_mean_after_mM_gp"], 0.122382, 9.83937, log=True)
    efficacy_score = .50 * h_score + .50 * coverage_score
    source_score = anchored(X[:, names.index("effective_source_multiplier")], 1.44326, 705.85, log=True)
    hotspot_score = anchored(ratio, 1.59276363, 2.75477416)
    burden_score = .55 * source_score + .45 * hotspot_score
    F = np.column_stack([
        -efficacy_score,
        -oxygen_score,
        burden_score,
    ])
    limits = cfg["constraints"]
    g_ad = np.maximum(0, p["ad_distance"] - surrogate.ad["cv_distance_95th_percentile"]) / surrogate.ad["cv_distance_95th_percentile"]
    g_glucose = np.maximum(0, limits["gp_glucose_lower95_min_mM"] - p["glucose_at_carrier_mM_gp_lo95"]) / limits["gp_glucose_lower95_min_mM"]
    g_o2 = np.maximum(0, limits["gp_O2_lower95_min_mM"] - p["O2_mean_after_mM_gp_lo95"]) / limits["gp_O2_lower95_min_mM"]
    cv = g_ad + g_glucose + g_o2
    p["efficacy_score"] = efficacy_score
    p["oxygen_support_score"] = oxygen_score
    p["burden_score"] = burden_score
    return X, F, cv, p, ratio


def dominates(i, j, F, cv):
    fi, fj = cv[i] <= 1e-12, cv[j] <= 1e-12
    if fi != fj:
        return fi
    if not fi:
        return cv[i] < cv[j] - 1e-14
    return bool(np.all(F[i] <= F[j]) and np.any(F[i] < F[j]))


def nondominated_sort(F, cv):
    n = len(F)
    dominated = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    fronts = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(i, j, F, cv):
                dominated[i].append(j)
                count[j] += 1
            elif dominates(j, i, F, cv):
                dominated[j].append(i)
                count[i] += 1
    fronts[0] = np.where(count == 0)[0].tolist()
    rank = np.full(n, n, dtype=int)
    level = 0
    while level < len(fronts) and fronts[level]:
        next_front = []
        for i in fronts[level]:
            rank[i] = level
            for j in dominated[i]:
                count[j] -= 1
                if count[j] == 0:
                    next_front.append(j)
        level += 1
        if next_front:
            fronts.append(next_front)
    return fronts, rank


def crowding(F, front):
    d = np.zeros(len(F))
    if len(front) <= 2:
        d[front] = np.inf
        return d
    idx = np.array(front)
    for k in range(F.shape[1]):
        order = idx[np.argsort(F[idx, k])]
        d[order[0]] = d[order[-1]] = np.inf
        span = F[order[-1], k] - F[order[0], k]
        if span > 1e-15:
            d[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / span
    return d


def tournament(rng, rank, distance):
    a, b = rng.integers(0, len(rank), 2)
    if rank[a] != rank[b]:
        return a if rank[a] < rank[b] else b
    if distance[a] != distance[b]:
        return a if distance[a] > distance[b] else b
    return a if rng.random() < 0.5 else b


def make_offspring(U, rank, distance, cfg, rng):
    n, d = U.shape
    children = []
    eta_c = cfg["sbx_distribution_index"]
    eta_m = cfg["mutation_distribution_index"]
    while len(children) < n:
        p1, p2 = U[tournament(rng, rank, distance)].copy(), U[tournament(rng, rank, distance)].copy()
        if rng.random() < cfg["crossover_probability"]:
            u = rng.random(d)
            beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
            c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
            c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
        else:
            c1, c2 = p1, p2
        for child in (c1, c2):
            mask = rng.random(d) < cfg["mutation_probability_per_variable"]
            r = rng.random(d)
            delta = np.where(r < 0.5, (2 * r) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - r)) ** (1 / (eta_m + 1)))
            child[mask] += delta[mask]
            children.append(np.clip(child, 0, 1))
            if len(children) == n:
                break
    return np.array(children)


def lhs(n, d, rng):
    U = np.empty((n, d))
    for j in range(d):
        U[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return U


def environmental_select(U, F, cv, n):
    fronts, rank = nondominated_sort(F, cv)
    selected = []
    for front in fronts:
        if len(selected) + len(front) <= n:
            selected.extend(front)
        else:
            dist = crowding(F, front)
            selected.extend(sorted(front, key=lambda i: dist[i], reverse=True)[: n - len(selected)])
            break
    selected = np.array(selected, dtype=int)
    return U[selected], F[selected], cv[selected]


def minmax(v, benefit=True):
    v = np.asarray(v, float)
    score = (v - v.min()) / max(float(v.max() - v.min()), 1e-12)
    return score if benefit else 1 - score


def select_representatives(X, p, ratio, names):
    source = X[:, names.index("effective_source_multiplier")]
    scores = np.column_stack([
        minmax(np.log10(np.maximum(p["H_AUC_mean_mM_h_gp"], 1e-12))),
        minmax(p["H_relative50_coverage_xgb"]),
        minmax(p["hypoxia_relief_points_xgb"]),
        minmax(np.log10(np.maximum(ratio, 1e-12)), benefit=False),
        minmax(np.log10(source), benefit=False),
    ])
    definitions = [
        ("BAL", "balanced_knee", np.argmin(np.sqrt(((1 - scores) ** 2).mean(1)))),
        ("EFF", "efficacy_first", np.argmax(.55 * scores[:, 0] + .25 * scores[:, 1] + .20 * scores[:, 2])),
        ("COV", "coverage_first", np.argmax(.70 * scores[:, 1] + .15 * scores[:, 0] + .15 * scores[:, 3])),
        ("OXY", "oxygen_first", np.argmax(.70 * scores[:, 2] + .15 * scores[:, 1] + .15 * scores[:, 4])),
        ("LOW", "low_dose", np.argmax(.70 * scores[:, 4] + .15 * scores[:, 0] + .15 * scores[:, 1])),
        ("UNI", "uniform_exposure", np.argmax(.65 * scores[:, 3] + .20 * scores[:, 1] + .15 * scores[:, 0])),
    ]
    chosen, used = [], set()
    for prefix, role, idx in definitions:
        order = np.argsort(-({
            "balanced_knee": -np.sqrt(((1 - scores) ** 2).mean(1)),
            "efficacy_first": .55 * scores[:, 0] + .25 * scores[:, 1] + .20 * scores[:, 2],
            "coverage_first": .70 * scores[:, 1] + .15 * scores[:, 0] + .15 * scores[:, 3],
            "oxygen_first": .70 * scores[:, 2] + .15 * scores[:, 1] + .15 * scores[:, 4],
            "low_dose": .70 * scores[:, 4] + .15 * scores[:, 0] + .15 * scores[:, 1],
            "uniform_exposure": .65 * scores[:, 3] + .20 * scores[:, 1] + .15 * scores[:, 0],
        }[role]))
        idx = next((int(k) for k in order if int(k) not in used), int(idx))
        used.add(idx)
        chosen.append((f"{prefix}-{len(chosen)+1:02d}", role, idx, scores[idx]))
    return chosen


def load_training_rows(names):
    with DATA.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return [r["sample_id"] for r in rows], np.array([[float(r[k]) for k in names] for r in rows])


def rf_selected_predictions(X, targets):
    prep = json.loads((SUR / "models" / "preprocessing.json").read_text(encoding="utf-8"))
    A = X.copy()
    for j, key in enumerate(prep["inputs"]):
        if key in prep["log10_inputs"]:
            A[:, j] = np.log10(A[:, j])
    A = (A - np.array(prep["x_mean"])) / np.array(prep["x_std"])
    out = {}
    for target in targets:
        j = prep["targets"].index(target)
        with gzip.open(SUR / "models" / f"random_forest_{target}.json.gz", "rt", encoding="utf-8") as handle:
            forest = json.load(handle)
        z = predict_forest(forest, A)[:, 0] * prep["z_std"][j] + prep["z_mean"][j]
        out[target] = inverse_y(z, prep["target_transforms"][target])
    return out


def scatter_figure(path, X, p, ratio, selected, names):
    W, H = 1560, 520
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    source = X[:, names.index("effective_source_multiplier")]
    panels = [
        (np.log10(source), np.log10(p["H_AUC_mean_mM_h_gp"]), p["H_relative50_coverage_xgb"], "log10(source)", "log10(mean H2O2 AUC)", "color=coverage"),
        (ratio, p["H_relative50_coverage_xgb"], p["hypoxia_relief_points_xgb"], "peak/mean H2O2", "coverage", "color=hypoxia relief"),
        (np.log10(p["H_AUC_mean_mM_h_gp"]), p["hypoxia_relief_points_xgb"], np.log10(source), "log10(mean H2O2 AUC)", "hypoxia relief", "color=log10(source)"),
    ]
    for j, (xx, yy, cc, xl, yl, title) in enumerate(panels):
        x0, y0, size = 65 + j * 510, 65, 390
        xmin, xmax, ymin, ymax = xx.min(), xx.max(), yy.min(), yy.max()
        cmin, cmax = cc.min(), cc.max()
        draw.text((x0, 18), title, fill="#111827")
        draw.rectangle((x0, y0, x0 + size, y0 + size), outline="#111827", width=2)
        for i in range(len(X)):
            px = x0 + (xx[i] - xmin) / max(xmax - xmin, 1e-12) * size
            py = y0 + size - (yy[i] - ymin) / max(ymax - ymin, 1e-12) * size
            q = (cc[i] - cmin) / max(cmax - cmin, 1e-12)
            color = (int(35 + 210 * q), int(95 + 90 * (1 - q)), int(210 - 150 * q))
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
        for candidate_id, _, idx, _ in selected:
            px = x0 + (xx[idx] - xmin) / max(xmax - xmin, 1e-12) * size
            py = y0 + size - (yy[idx] - ymin) / max(ymax - ymin, 1e-12) * size
            draw.ellipse((px - 6, py - 6, px + 6, py + 6), outline="#000000", width=2)
            draw.text((px + 6, py - 10), candidate_id, fill="#000000")
        draw.text((x0 + 110, y0 + size + 18), xl, fill="#374151")
        draw.text((x0, y0 - 18), yl, fill="#374151")
    image.save(path)


def radar_figure(path, selected):
    W, H = 1260, 760
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    center, radius = (420, 380), 265
    labels = ["H2O2 mean", "coverage", "hypoxia relief", "uniformity", "low dose"]
    angles = [-math.pi / 2 + 2 * math.pi * k / 5 for k in range(5)]
    for level in np.linspace(.2, 1, 5):
        pts = [(center[0] + radius * level * math.cos(a), center[1] + radius * level * math.sin(a)) for a in angles]
        draw.line(pts + [pts[0]], fill="#CBD5E1", width=1)
    for a, label in zip(angles, labels):
        end = (center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
        draw.line((center, end), fill="#94A3B8", width=1)
        draw.text((center[0] + (radius + 35) * math.cos(a) - 45, center[1] + (radius + 35) * math.sin(a) - 8), label, fill="#111827")
    colors = ["#2563EB", "#DC2626", "#059669", "#7C3AED", "#D97706", "#0891B2"]
    for k, (candidate_id, role, _, scores) in enumerate(selected):
        pts = [(center[0] + radius * scores[i] * math.cos(angles[i]), center[1] + radius * scores[i] * math.sin(angles[i])) for i in range(5)]
        draw.line(pts + [pts[0]], fill=colors[k], width=4)
        draw.text((840, 175 + k * 65), f"{candidate_id}: {role}", fill=colors[k])
    draw.text((25, 18), "Representative Pareto candidates (front-normalized desirability)", fill="#111827")
    image.save(path)


def convergence_figure(path, history):
    W, H = 1200, 520
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    x0, y0, w, h = 80, 55, 1000, 380
    draw.rectangle((x0, y0, x0 + w, y0 + h), outline="#111827", width=2)
    generations = np.array([r["generation"] for r in history], float)
    best = np.array([r["best_balanced_desirability"] for r in history], float)
    median = np.array([r["median_balanced_desirability"] for r in history], float)
    for values, color, label in [(best, "#2563EB", "best balanced desirability"), (median, "#059669", "median balanced desirability")]:
        pts = []
        for g, v in zip(generations, values):
            px = x0 + (g - generations.min()) / max(generations.max() - generations.min(), 1) * w
            py = y0 + h - np.clip(v, 0, 1) * h
            pts.append((px, py))
        draw.line(pts, fill=color, width=4)
        draw.text((820, 80 if label.startswith("best") else 110), label, fill=color)
    draw.text((470, 460), "generation", fill="#374151")
    draw.text((15, 35), "score", fill="#374151")
    image.save(path)


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    cfg = json.loads((ROOT / "optimization_config.json").read_text(encoding="utf-8"))
    surrogate = MixedSurrogate()
    names = surrogate.prep["inputs"]
    rng = np.random.default_rng(cfg["random_seed"])
    n, d = cfg["population_size"], len(names)
    U = lhs(n, d, rng)

    # Seed 25% of the initial population with observed simulator designs for reliable feasibility.
    training_ids, training_X = load_training_rows(names)
    observed = encode(training_X, cfg, names)
    seed_idx = rng.choice(len(observed), n // 4, replace=False)
    U[: n // 4] = observed[seed_idx]

    history = []
    X, F, cv, p, ratio = evaluate(U, cfg, names, surrogate)
    for generation in range(cfg["generations"] + 1):
        fronts, rank = nondominated_sort(F, cv)
        distance = np.zeros(n)
        for front in fronts:
            distance += crowding(F, front)
        feasible = cv <= 1e-12
        rank0_feasible = int(np.sum(feasible & (rank == 0)))
        desirability = np.minimum.reduce([-F[feasible, 0], -F[feasible, 1], 1 - F[feasible, 2]]) if np.any(feasible) else np.array([0.0])
        history.append({"generation": generation, "feasible_count": int(feasible.sum()), "rank0_feasible_count": rank0_feasible, "best_balanced_desirability": float(desirability.max()), "median_balanced_desirability": float(np.median(desirability)), "minimum_constraint_violation": float(cv.min())})
        if generation == cfg["generations"]:
            break
        child = make_offspring(U, rank, distance, cfg, rng)
        combined = np.vstack([U, child])
        _, Fc, cvc, _, _ = evaluate(combined, cfg, names, surrogate)
        U, F, cv = environmental_select(combined, Fc, cvc, n)
        X, F, cv, p, ratio = evaluate(U, cfg, names, surrogate)
        if generation % 10 == 0:
            print(f"completed generation {generation + 1}/{cfg['generations']}", flush=True)

    fronts, rank = nondominated_sort(F, cv)
    pareto_idx = np.array([i for i in fronts[0] if cv[i] <= 1e-12], dtype=int)
    if not len(pareto_idx):
        raise RuntimeError("No feasible Pareto solutions; inspect constraints.")
    Xp = X[pareto_idx]
    pp = {k: (v[pareto_idx] if isinstance(v, np.ndarray) and len(v) == len(X) else v) for k, v in p.items()}
    rp = ratio[pareto_idx]
    selected = select_representatives(Xp, pp, rp, names)

    train_std = surrogate.transform_x(training_X)
    pareto_std = surrogate.transform_x(Xp)
    distances = np.sqrt(((pareto_std[:, None, :] - train_std[None, :, :]) ** 2).sum(2))
    nearest_idx = distances.argmin(1)
    pareto_rows = []
    for i in range(len(Xp)):
        row = {"pareto_id": f"P{i + 1:04d}", "nearest_training_sample": training_ids[nearest_idx[i]], "nearest_training_distance": float(distances[i, nearest_idx[i]])}
        row.update({name: float(Xp[i, j]) for j, name in enumerate(names)})
        row.update({
            "H_AUC_mean_mM_h_gp": float(pp["H_AUC_mean_mM_h_gp"][i]),
            "H_AUC_mean_gp_lo95": float(pp["H_AUC_mean_mM_h_gp_lo95"][i]),
            "H_AUC_mean_gp_hi95": float(pp["H_AUC_mean_mM_h_gp_hi95"][i]),
            "H_AUC_max_mM_h_gp": float(pp["H_AUC_max_mM_h_gp"][i]),
            "H_AUC_max_gp_lo95": float(pp["H_AUC_max_mM_h_gp_lo95"][i]),
            "H_AUC_max_gp_hi95": float(pp["H_AUC_max_mM_h_gp_hi95"][i]),
            "H2O2_peak_to_mean_ratio": float(rp[i]),
            "H_relative50_coverage_xgb": float(pp["H_relative50_coverage_xgb"][i]),
            "O2_mean_after_mM_gp": float(pp["O2_mean_after_mM_gp"][i]),
            "O2_mean_gp_lo95": float(pp["O2_mean_after_mM_gp_lo95"][i]),
            "hypoxia_relief_points_xgb": float(pp["hypoxia_relief_points_xgb"][i]),
            "glucose_at_carrier_mM_gp": float(pp["glucose_at_carrier_mM_gp"][i]),
            "glucose_gp_lo95": float(pp["glucose_at_carrier_mM_gp_lo95"][i]),
            "efficacy_score": float(pp["efficacy_score"][i]),
            "oxygen_support_score": float(pp["oxygen_support_score"][i]),
            "burden_score": float(pp["burden_score"][i]),
            "inside_applicability_domain": 1,
        })
        pareto_rows.append(row)
    write_csv(RES / "pareto_front_full.csv", pareto_rows)

    selected_X = np.array([Xp[item[2]] for item in selected])
    rf = rf_selected_predictions(selected_X, ["H_relative50_coverage", "hypoxia_relief_points"])
    selected_rows = []
    for k, (candidate_id, role, idx, scores) in enumerate(selected):
        base = dict(pareto_rows[idx])
        base.pop("pareto_id")
        base = {"candidate_id": candidate_id, "selection_role": role, **base}
        base["H_relative50_coverage_rf"] = float(rf["H_relative50_coverage"][k])
        base["coverage_xgb_rf_abs_difference"] = abs(base["H_relative50_coverage_xgb"] - base["H_relative50_coverage_rf"])
        base["hypoxia_relief_points_rf"] = float(rf["hypoxia_relief_points"][k])
        base["hypoxia_xgb_rf_abs_difference"] = abs(base["hypoxia_relief_points_xgb"] - base["hypoxia_relief_points_rf"])
        base["model_disagreement_flag"] = "HIGH_REVALIDATE_FIRST" if (base["coverage_xgb_rf_abs_difference"] > 0.10 or base["hypoxia_xgb_rf_abs_difference"] > 0.20) else "MODERATE_OR_LOW"
        base["front_normalized_balanced_score"] = float(scores.mean())
        selected_rows.append(base)
    write_csv(RES / "selected_candidates.csv", selected_rows)

    queue = []
    validation_order = sorted(selected_rows, key=lambda r: (r["model_disagreement_flag"] != "HIGH_REVALIDATE_FIRST", -r["front_normalized_balanced_score"]))
    validation_priority = {r["candidate_id"]: i + 1 for i, r in enumerate(validation_order)}
    for row in selected_rows:
        cid = row["candidate_id"]
        jobs = [("nominal", 0.2, 1.0, 1.0), ("source_minus10pct", 0.2, 0.9, 1.0), ("source_plus10pct", 0.2, 1.1, 1.0), ("decay_minus10pct", 0.2, 1.0, 0.9), ("decay_plus10pct", 0.2, 1.0, 1.1)]
        if row["selection_role"] in ["balanced_knee", "efficacy_first"]:
            jobs += [("grid_coarse_check", 0.4, 1.0, 1.0), ("grid_fine_check", 0.1, 1.0, 1.0)]
        for job, grid, source_factor, decay_factor in jobs:
            queue.append({"candidate_id": cid, "priority": validation_priority[cid], "model_disagreement_flag": row["model_disagreement_flag"], "job": job, "grid_spacing_um": grid, "effective_source_factor": source_factor, "H2O2_decay_factor": decay_factor, "required_outputs": "all six outputs + mass balance + convergence status", "acceptance": "finite solution; nominal prediction error recorded; 0.2/0.1 um key outputs within 5% for top candidates"})
    write_csv(RES / "v2_revalidation_queue.csv", queue)
    write_csv(RES / "convergence_history.csv", history)

    scatter_figure(FIG / "Fig_01_pareto_tradeoffs.png", Xp, pp, rp, selected, names)
    radar_figure(FIG / "Fig_02_selected_candidate_radar.png", selected)
    convergence_figure(FIG / "Fig_03_nsga2_convergence.png", history)

    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "constraint-dominated NSGA-II",
        "random_seed": cfg["random_seed"],
        "population_size": n,
        "generations": cfg["generations"],
        "surrogate_evaluations_approx": n * (1 + 2 * cfg["generations"]),
        "pareto_objectives": cfg["objectives"],
        "feasible_final_population": int(np.sum(cv <= 1e-12)),
        "pareto_solutions": len(pareto_rows),
        "representative_candidates": len(selected_rows),
        "v2_revalidation_jobs": len(queue),
        "models": {"smooth_outputs": "Gaussian process", "threshold_outputs": "XGBoost", "cross_check": "Random forest"},
        "constraints": cfg["constraints"],
        "disclaimer": "Surrogate of V2 simulations; not wet-lab efficacy or safety evidence.",
    }
    (RES / "optimization_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    table = []
    for row in selected_rows:
        table.append(f"| {row['candidate_id']} | {row['selection_role']} | {row['effective_source_multiplier']:.2f} | {row['H_AUC_mean_mM_h_gp']:.4g} | {row['H_relative50_coverage_xgb']:.3f} | {row['hypoxia_relief_points_xgb']:.3f} | {row['H2O2_peak_to_mean_ratio']:.2f} | {row['glucose_gp_lo95']:.2f} |")
    high_disagreement = sum(r["model_disagreement_flag"] == "HIGH_REVALIDATE_FIRST" for r in selected_rows)
    report = f"""# GCO@AM主动学习V2版多目标优化与Pareto筛选报告

## 1. 优化结果

采用通过6点锁定确认集验收的286行主动学习代理模型，并运行约束支配NSGA-II。在10维设计空间使用{cfg['population_size']}个个体、{cfg['generations']}代，最终获得{len(pareto_rows)}个满足约束的非支配解，并从中选出{len(selected_rows)}个功能定位不同的代表候选。

## 2. 模型与目标

GP预测平均/最大H₂O₂ AUC、平均O₂和载体处葡萄糖；XGBoost预测H₂O₂覆盖率与缺氧改善；RF只对入选候选进行模型分歧核验。为避免五目标导致几乎所有个体互不支配，将机制相关指标合成为三个透明目标：疗效分数（平均H₂O₂与覆盖率各50%）、供氧分数（缺氧改善65%、平均O₂ 35%）和负担分数（源强55%、H₂O₂峰均比45%）。归一化锚点固定为256组V2数据的第5和第95百分位，不随优化代数变化。

约束包括：位于经验适用域内、GP校准95%下限的载体处葡萄糖不低于6.0 mM、平均O₂不低于0.12 mM。后两项取自256组V2数据约第5百分位，是防止严重底物/氧耗竭的计算筛选线，不是临床安全阈值。

## 3. 代表候选

| 候选 | 定位 | 源强倍数 | 平均H₂O₂ AUC | 覆盖率 | 缺氧改善 | H₂O₂峰均比 | 葡萄糖下限 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

这些候选不是简单按单一综合分数排序：平衡型用于主方案，疗效型给出性能上界，覆盖型强调空间均匀，供氧型强调缺氧恢复，低剂量型控制源强，均匀暴露型控制热点。

## 4. 可信度控制

- 所有解均通过代理模型适用域约束，并记录最近训练样本；
- GP连续响应使用经折外残差校准的95%区间；
- 覆盖率和缺氧改善同时给出XGBoost与RF预测差异，作为模型不确定性的提示；
- {high_disagreement}/{len(selected_rows)}个代表候选因阈值响应模型分歧较大被标记为`HIGH_REVALIDATE_FIRST`，该标记会提高其V2复算优先级，而不是直接剔除潜在高性能方案；
- 固定随机种子、边界、目标、约束和遗传参数，流程可复现；
- `v2_revalidation_queue.csv`安排{len(queue)}项名义、高低源强、H₂O₂衰减扰动和网格收敛复算。

## 5. 使用边界

Pareto结果优化的是V2机制仿真代理，不是湿实验杀菌率或细胞安全性。H₂O₂峰均比只是热点代理指标，不能表述为已证明无毒。最终答辩应将候选称为“计算优选设计”，待V2高分辨率复算以及后续湿实验验证。
"""
    (ROOT / "GCOAM_多目标优化与Pareto筛选报告.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
