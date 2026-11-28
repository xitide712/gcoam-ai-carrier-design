#!/usr/bin/env python3
"""Reproduce paper curves with a dependency-free zero-dimensional ODE model.

The fitted parameters are observable-level effective parameters. They are not
GOx/CAT intrinsic kinetic constants and do not identify enzyme or CaO2 loading.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "digitized_curves.csv"
CONFIG = ROOT / "model_config.json"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

COLORS = {
    "H2O2_pH7": "#6B7280", "H2O2_pH6": "#2563EB",
    "H2O2_pH5": "#F59E0B", "H2O2_pH4": "#DC2626",
    "O2_GCO": "#0F766E", "Gluconate_G": "#64748B",
    "Gluconate_GC": "#7C3AED", "Gluconate_GCO": "#DC2626",
}


def model(t: float, amplitude: float, rate: float, shape: float = 1.0) -> float:
    return amplitude * (1.0 - math.exp(-((rate * t) ** shape)))


def log_grid(lo: float, hi: float, n: int):
    a, b = math.log10(lo), math.log10(hi)
    for i in range(n):
        yield 10.0 ** (a + (b - a) * i / (n - 1))


def fit_saturation(times, values, k_min, k_max, n_grid, amplitude_cap=None):
    """One-dimensional deterministic search; amplitude is solved analytically."""
    best = None
    for rate in log_grid(k_min, k_max, n_grid):
        basis = [1.0 - math.exp(-rate * t) for t in times]
        denom = sum(v * v for v in basis)
        amplitude = sum(y * v for y, v in zip(values, basis)) / denom if denom else 0.0
        amplitude = max(0.0, amplitude)
        if amplitude_cap is not None:
            amplitude = min(amplitude, amplitude_cap)
        predictions = [amplitude * v for v in basis]
        sse = sum((y - p) ** 2 for y, p in zip(values, predictions))
        if best is None or sse < best[0]:
            best = (sse, amplitude, rate, predictions)
    sse, amplitude, rate, predictions = best
    mean_y = sum(values) / len(values)
    sst = sum((y - mean_y) ** 2 for y in values)
    residuals = [y - p for y, p in zip(values, predictions)]
    return {
        "amplitude": amplitude, "rate": rate, "shape": 1.0, "predictions": predictions,
        "sse": sse, "r2": 1.0 - sse / sst if sst else 1.0,
        "rmse": math.sqrt(sse / len(values)),
        "mae": sum(abs(r) for r in residuals) / len(values),
        "max_abs_error": max(abs(r) for r in residuals),
    }


def fit_weibull_activation(times, values, k_min, k_max, n_grid, amplitude_cap=None):
    """Fit Y=A[1-exp(-(kt)^n)] for activation-limited oxygen generation."""
    best = None
    k_points = max(800, min(1600, n_grid // 50))
    for j in range(251):
        shape = 0.5 + 2.5 * j / 250
        for rate in log_grid(k_min, k_max, k_points):
            basis = [1.0 - math.exp(-((rate * t) ** shape)) for t in times]
            denom = sum(v * v for v in basis)
            amplitude = sum(y * v for y, v in zip(values, basis)) / denom if denom else 0.0
            amplitude = max(0.0, amplitude)
            if amplitude_cap is not None: amplitude = min(amplitude, amplitude_cap)
            predictions = [amplitude * v for v in basis]
            sse = sum((y-p)**2 for y,p in zip(values,predictions))
            if best is None or sse < best[0]: best=(sse,amplitude,rate,shape,predictions)
    sse, amplitude, rate, shape, predictions = best
    mean_y=sum(values)/len(values); sst=sum((y-mean_y)**2 for y in values)
    residuals=[y-p for y,p in zip(values,predictions)]
    return {"amplitude":amplitude,"rate":rate,"shape":shape,"predictions":predictions,"sse":sse,
            "r2":1-sse/sst if sst else 1.0,"rmse":math.sqrt(sse/len(values)),
            "mae":sum(abs(r) for r in residuals)/len(values),"max_abs_error":max(abs(r) for r in residuals)}


def leave_one_out_range(times, values, settings, cap, family):
    fits = []
    for omitted in range(1, len(times)):  # retain the measured zero as the initial condition
        t = [v for i, v in enumerate(times) if i != omitted]
        y = [v for i, v in enumerate(values) if i != omitted]
        if family == "weibull_activation":
            fits.append(fit_weibull_activation(t, y, settings[0], settings[1], settings[2], cap))
        else:
            fits.append(fit_saturation(t, y, settings[0], settings[1], min(settings[2],30000), cap))
    return (min(f["rate"] for f in fits), max(f["rate"] for f in fits),
            min(f["amplitude"] for f in fits), max(f["amplitude"] for f in fits),
            min(f["shape"] for f in fits), max(f["shape"] for f in fits))


def load_data():
    grouped = defaultdict(list)
    with DATA.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            row["time"] = float(row["time"])
            row["value"] = float(row["value"])
            grouped[row["dataset"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["time"])
    return grouped


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)


def svg_plot(path, title, xlabel, ylabel, series, x_max, y_max):
    width, height = 1000, 650
    left, right, top, bottom = 105, 35, 70, 95
    pw, ph = width-left-right, height-top-bottom
    def sx(x): return left + x / x_max * pw
    def sy(y): return top + ph - y / y_max * ph
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="35" text-anchor="middle" font-family="Arial" font-size="24" font-weight="bold">{title}</text>']
    for i in range(6):
        x = x_max*i/5; px=sx(x)
        parts += [f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{top+ph}" stroke="#E5E7EB"/>',
                  f'<text x="{px:.1f}" y="{top+ph+28}" text-anchor="middle" font-family="Arial" font-size="15">{x:g}</text>']
        y = y_max*i/5; py=sy(y)
        parts += [f'<line x1="{left}" y1="{py:.1f}" x2="{left+pw}" y2="{py:.1f}" stroke="#E5E7EB"/>',
                  f'<text x="{left-15}" y="{py+5:.1f}" text-anchor="end" font-family="Arial" font-size="15">{y:.1f}</text>']
    parts += [f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#111827" stroke-width="2"/>',
              f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#111827" stroke-width="2"/>',
              f'<text x="{left+pw/2}" y="{height-30}" text-anchor="middle" font-family="Arial" font-size="18">{xlabel}</text>',
              f'<text x="28" y="{top+ph/2}" text-anchor="middle" transform="rotate(-90 28 {top+ph/2})" font-family="Arial" font-size="18">{ylabel}</text>']
    legend_x, legend_y = left + 20, top + 20
    for idx, item in enumerate(series):
        color = item["color"]
        points = " ".join(f'{sx(x):.2f},{sy(y):.2f}' for x,y in item["curve"])
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x,y in item["points"]:
            parts.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="5" fill="white" stroke="{color}" stroke-width="3"/>')
        ly=legend_y+idx*27
        parts += [f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x+30}" y2="{ly}" stroke="{color}" stroke-width="3"/>',
                  f'<circle cx="{legend_x+15}" cy="{ly}" r="4" fill="white" stroke="{color}" stroke-width="2"/>',
                  f'<text x="{legend_x+40}" y="{ly+5}" font-family="Arial" font-size="15">{item["label"]}</text>']
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    grouped = load_data()
    settings = (config["fit"]["k_min"], config["fit"]["k_max"], config["fit"]["grid_points"])
    fit_rows, prediction_rows, fits = [], [], {}
    for dataset, rows in grouped.items():
        times=[r["time"] for r in rows]; values=[r["value"] for r in rows]
        is_gluconate=dataset.startswith("Gluconate")
        cap=config["fit"]["gluconate_upper_bound_mM"] if is_gluconate else None
        family=config["dataset_models"].get(dataset,config["dataset_models"]["default"])
        fitter=fit_weibull_activation if family == "weibull_activation" else fit_saturation
        primary=fitter(times, values, *settings, amplitude_cap=cap)
        unconstrained=fitter(times, values, *settings, amplitude_cap=None)
        fits[dataset]=primary
        loo=leave_one_out_range(times, values, settings, cap, family)
        for mode, fit in (("primary_mass_balanced" if is_gluconate else "primary", primary),
                          ("unconstrained", unconstrained)):
            fit_rows.append({
                "dataset":dataset,"figure":rows[0]["figure"],"group":rows[0]["group"],"model_family":family,"fit_mode":mode,
                "amplitude":f'{fit["amplitude"]:.7g}',"amplitude_unit":rows[0]["value_unit"],
                "rate":f'{fit["rate"]:.9g}',"rate_unit":f'{rows[0]["time_unit"]}^-1',
                "rate_s^-1":f'{fit["rate"]/(3600 if rows[0]["time_unit"]=="h" else 60):.9g}',
                "shape_n":f'{fit["shape"]:.6g}',
                "r2":f'{fit["r2"]:.6f}',"rmse":f'{fit["rmse"]:.6g}',"mae":f'{fit["mae"]:.6g}',
                "max_abs_error":f'{fit["max_abs_error"]:.6g}',
                "loo_rate_min":f'{loo[0]:.9g}' if mode.startswith("primary") else "",
                "loo_rate_max":f'{loo[1]:.9g}' if mode.startswith("primary") else "",
                "loo_amplitude_min":f'{loo[2]:.7g}' if mode.startswith("primary") else "",
                "loo_amplitude_max":f'{loo[3]:.7g}' if mode.startswith("primary") else "",
                "loo_shape_min":f'{loo[4]:.6g}' if mode.startswith("primary") else "",
                "loo_shape_max":f'{loo[5]:.6g}' if mode.startswith("primary") else "",
            })
        dense_n=241
        for i in range(dense_n):
            t=max(times)*i/(dense_n-1)
            prediction_rows.append({"dataset":dataset,"time":f'{t:.6g}',"time_unit":rows[0]["time_unit"],
                                    "prediction":f'{model(t,primary["amplitude"],primary["rate"],primary["shape"]):.7g}',
                                    "value_unit":rows[0]["value_unit"],"fit_mode":"primary"})
    fields=list(fit_rows[0].keys())
    write_csv(RESULTS/"fit_metrics_and_parameters.csv",fit_rows,fields)
    write_csv(RESULTS/"model_predictions.csv",prediction_rows,list(prediction_rows[0].keys()))

    panels=[
        ("Fig_01_H2O2_pH.svg","Fig. 4.10A reproduction: H2O2 release","Time (h)","H2O2 (mM)",
         ["H2O2_pH7","H2O2_pH6","H2O2_pH5","H2O2_pH4"],12,6.2),
        ("Fig_02_O2_GCO.svg","Fig. 4.10B reproduction: GCO@AM oxygen generation","Time (min)","Delta O2 (mg/L)",
         ["O2_GCO"],30,7.0),
        ("Fig_03_Gluconate_groups.svg","Fig. 4.11A reproduction: D-gluconate formation","Time (h)","D-Gluconate (mM)",
         ["Gluconate_G","Gluconate_GC","Gluconate_GCO"],4,21),
    ]
    for filename,title,xlabel,ylabel,names,xmax,ymax in panels:
        series=[]
        for name in names:
            rows=grouped[name]; fit=fits[name]
            curve=[(xmax*i/240,model(xmax*i/240,fit["amplitude"],fit["rate"],fit["shape"])) for i in range(241)]
            series.append({"label":rows[0]["group"],"color":COLORS[name],"curve":curve,
                           "points":[(r["time"],r["value"]) for r in rows]})
        svg_plot(FIGURES/filename,title,xlabel,ylabel,series,xmax,ymax)

    anchor_pred=model(30,fits["O2_GCO"]["amplitude"],fits["O2_GCO"]["rate"],fits["O2_GCO"]["shape"])
    log={"run_utc":datetime.now(timezone.utc).isoformat(),"python":"standard-library only",
         "datasets":len(grouped),"observations":sum(len(v) for v in grouped.values()),
         "model_equation":config["equation"],"mass_balance_cap_mM":config["fit"]["gluconate_upper_bound_mM"],
         "paper_O2_anchor_30min_mg_L":config["paper_anchor"]["O2_GCO_30_min_mg_L"],
         "model_O2_30min_mg_L":anchor_pred,
         "warning":"Digitized means are not independent biological replicates; LOO ranges are stability diagnostics, not confidence intervals."}
    (RESULTS/"run_log.json").write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(log,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
