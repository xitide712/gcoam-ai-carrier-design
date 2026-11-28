#!/usr/bin/env python3
"""2D reaction-diffusion V1 for the GCO@AM Janus carrier.

The model is a periodic representative cross-sectional cell. Paper-calibrated
zero-dimensional curves define the cell-average source strength; FFT diffusion
then resolves the spatial field. Absolute single-particle flux is not identifiable
without particle number concentration, so cell size is reported as a physical
sensitivity parameter rather than hidden as a fitted constant.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "model_config.json"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def observable(t, amplitude, rate, shape=1.0):
    return amplitude * (1.0 - np.exp(-((rate * t) ** shape)))


def observable_rate(t, amplitude, rate, shape=1.0):
    if t <= 0.0 and shape > 1.0:
        return 0.0
    x = max(rate * t, 1e-300)
    return amplitude * shape * rate * (x ** (shape - 1.0)) * math.exp(-(x ** shape))


def geometry(cell_um, dx_um, geom):
    n = int(round(cell_um / dx_um))
    if n % 2: n += 1
    dx_um = cell_um / n
    axis = (np.arange(n) + 0.5) * dx_um - cell_um / 2
    x, y = np.meshgrid(axis, axis, indexing="xy")
    head = (x - geom["head_center_x"])**2 + y**2 <= geom["head_radius"]**2
    tail = ((x >= geom["tail_x_min"]) & (x <= geom["tail_x_max"]) &
            (np.abs(y) <= geom["tail_half_width"]))
    source = tail & ~head
    if not np.any(source): raise ValueError("Grid is too coarse to resolve the tail source region")
    return axis, x, y, head, tail, source, dx_um


def simulate(cell_um, dx_um, dt_s, end_s, snapshot_s, diffusivity, amplitude, rate, shape, geom):
    axis, x, y, head, tail, mask, actual_dx = geometry(cell_um, dx_um, geom)
    n = len(axis); dx_m = actual_dx * 1e-6
    freq = 2*np.pi*np.fft.fftfreq(n, d=dx_m)
    kx, ky = np.meshgrid(freq, freq, indexing="xy")
    lam = diffusivity * (kx*kx + ky*ky)
    decay = np.exp(-lam * dt_s)
    source_factor = np.empty_like(lam)
    nonzero = lam > 0
    source_factor[nonzero] = (1.0-decay[nonzero])/lam[nonzero]
    source_factor[~nonzero] = dt_s
    field = np.zeros((n,n), dtype=np.float64)
    mask_float = mask.astype(np.float64)
    localization = 1.0 / mask_float.mean()
    wanted = sorted(set(float(v) for v in snapshot_s))
    captures = {}; mean_errors=[]; min_seen=0.0
    steps = int(math.ceil(end_s/dt_s))
    for step in range(steps):
        t0=step*dt_s; step_dt=min(dt_s,end_s-t0); tm=t0+step_dt/2
        if step_dt != dt_s:
            decay_step=np.exp(-lam*step_dt)
            factor_step=np.empty_like(lam)
            factor_step[nonzero]=(1.0-decay_step[nonzero])/lam[nonzero]
            factor_step[~nonzero]=step_dt
        else:
            decay_step=decay; factor_step=source_factor
        # Exact cell-average increment from the calibrated analytic curve.
        # This preserves mass balance even for the n>1 oxygen activation model.
        source_mean=(float(observable(t0+step_dt,amplitude,rate,shape))-
                     float(observable(t0,amplitude,rate,shape)))/step_dt
        source_field = source_mean * localization * mask_float
        # Exact spectral integration for a source held constant over the step:
        # C_hat(t+dt)=exp(-lambda*dt)C_hat + (1-exp(-lambda*dt))/lambda*S_hat.
        field_hat = np.fft.fft2(field)*decay_step + np.fft.fft2(source_field)*factor_step
        field = np.fft.ifft2(field_hat).real
        field[field < -1e-12] = 0.0
        t1=t0+step_dt
        analytic=float(observable(t1,amplitude,rate,shape))
        mean_errors.append(abs(float(field.mean())-analytic)/max(abs(analytic),1e-12))
        min_seen=min(min_seen,float(field.min()))
        for target in wanted:
            if target not in captures and t1+1e-9 >= target:
                captures[target]=field.copy()
    return {"axis_um":axis,"head":head,"tail":tail,"source":mask,"snapshots":captures,
            "final":field,"dx_um":actual_dx,"n":n,"max_mean_relative_error":max(mean_errors),
            "min_concentration":min_seen,"source_area_fraction":float(mask.mean())}


def write_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def diverging_rgb(arr, vmax):
    z=np.clip(arr/max(vmax,1e-15),-1,1)
    rgb=np.empty(arr.shape+(3,),dtype=np.uint8)
    pos=z>=0; neg=~pos
    rgb[...,0]=np.where(pos,255,255*(1+z)).astype(np.uint8)
    rgb[...,1]=np.where(pos,255*(1-z),255*(1+z)).astype(np.uint8)
    rgb[...,2]=np.where(pos,255*(1-z),255).astype(np.uint8)
    return rgb


def mask_edge(mask):
    return mask & ~(np.roll(mask,1,0)&np.roll(mask,-1,0)&np.roll(mask,1,1)&np.roll(mask,-1,1))


def heatmap_strip(path, title, result, times, value_label, mean_transform=lambda x:x):
    font=ImageFont.load_default(); panels=[]
    deviations=[(result["snapshots"][t]-result["snapshots"][t].mean())*1000 for t in times]
    vmax=max(float(np.max(np.abs(v))) for v in deviations)
    head_edge=mask_edge(result["head"]); tail_edge=mask_edge(result["tail"])
    for t,dev in zip(times,deviations):
        rgb=diverging_rgb(np.flipud(dev),vmax)
        rgb[np.flipud(head_edge)]=[20,20,20]; rgb[np.flipud(tail_edge)]=[30,30,30]
        image=Image.fromarray(rgb).resize((480,480),Image.Resampling.NEAREST)
        panel=Image.new("RGB",(500,555),"white"); panel.paste(image,(10,45)); d=ImageDraw.Draw(panel)
        mean_value=mean_transform(float(result["snapshots"][t].mean()))
        d.text((10,10),f"t={t/60:g} min | mean={mean_value:.4g} {value_label}",fill="#111827",font=font)
        d.text((10,530),f"spatial deviation: +/-{vmax:.3g} uM",fill="#374151",font=font)
        panels.append(panel)
    canvas=Image.new("RGB",(500*len(panels),600),"white"); d=ImageDraw.Draw(canvas)
    d.text((15,8),title,fill="#111827",font=font)
    for i,p in enumerate(panels): canvas.paste(p,(500*i,35))
    canvas.save(path)


def geometry_figure(path,result,geom):
    n=result["n"]; rgb=np.full((n,n,3),255,dtype=np.uint8)
    rgb[result["tail"]]=[147,197,253]; rgb[result["head"]]=[250,204,21]
    image=Image.fromarray(np.flipud(rgb)).resize((720,720),Image.Resampling.NEAREST)
    canvas=Image.new("RGB",(900,800),"white"); canvas.paste(image,(40,40)); d=ImageDraw.Draw(canvas)
    d.text((40,15),"GCO@AM 2D periodic representative cell",fill="#111827")
    d.text((775,80),"Au/Pt head",fill="#92400E"); d.text((775,110),"porous tail",fill="#1D4ED8")
    d.text((775,150),f"cell: {geom['cell_size']} um",fill="#111827")
    d.text((775,180),f"dx: {result['dx_um']:.3g} um",fill="#111827")
    # Add a carrier-scale inset because the 1.8 um particle is intentionally
    # small relative to the 20 um representative cell.
    axis=result["axis_um"]; idx=np.where((axis>=-1.4)&(axis<=1.4))[0]
    crop=Image.fromarray(np.flipud(rgb[np.ix_(idx,idx)])).resize((250,250),Image.Resampling.NEAREST)
    canvas.paste(crop,(620,260)); d.rectangle((619,259,871,511),outline="#111827",width=2)
    d.text((620,520),"carrier-scale inset (-1.4 to 1.4 um)",fill="#111827")
    canvas.save(path)


def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    geom=cfg["geometry_um"]; num=cfg["numerics"]; trans=cfg["transport_m2_s"]; cal=cfg["zero_dimensional_calibration"]; snaps=cfg["snapshots"]
    h=cal["H2O2_pH6"]; o=cal["DeltaO2_GCO"]; p=cal["gluconate_GCO"]
    o_amp=o["amplitude_mg_L"]/32.0
    runs={
      "H2O2":simulate(geom["cell_size"],num["dx_um"],num["dt_H2O2_s"],max(snaps["H2O2_s"]),snaps["H2O2_s"],trans["H2O2"],h["amplitude_mol_m3"],h["rate_s_1"],h["shape"],geom),
      "O2":simulate(geom["cell_size"],num["dx_um"],num["dt_O2_s"],max(snaps["O2_s"]),snaps["O2_s"],trans["O2"],o_amp,o["rate_s_1"],o["shape"],geom),
      "Gluconate":simulate(geom["cell_size"],num["dx_um"],num["dt_gluconate_s"],max(snaps["gluconate_s"]),snaps["gluconate_s"],trans["glucose_gluconate_effective"],p["amplitude_mol_m3"],p["rate_s_1"],p["shape"],geom)
    }
    summary=[]
    for species,res in runs.items():
        for t,field in sorted(res["snapshots"].items()):
            summary.append({"species":species,"time_s":t,"mean_mol_m3":f"{field.mean():.9g}","min_mol_m3":f"{field.min():.9g}","max_mol_m3":f"{field.max():.9g}","peak_to_peak_uM":f"{(field.max()-field.min())*1000:.9g}","dx_um":res["dx_um"],"cell_um":geom["cell_size"]})
    write_csv(RESULTS/"spatial_summary.csv",summary)

    profiles=[]
    center_idx=int(np.argmin(np.abs(runs["H2O2"]["axis_um"])))
    for species,res in runs.items():
        t=max(res["snapshots"]); field=res["snapshots"][t]; line=field[center_idx,:]
        for x,val in zip(res["axis_um"],line):
            profiles.append({"species":species,"time_s":t,"x_um":f"{x:.7g}","centerline_mol_m3":f"{val:.9g}","deviation_uM":f"{(val-field.mean())*1000:.9g}"})
    write_csv(RESULTS/"centerline_profiles.csv",profiles)

    np.savez_compressed(RESULTS/"field_snapshots.npz",axis_um=runs["H2O2"]["axis_um"],head=runs["H2O2"]["head"],tail=runs["H2O2"]["tail"],
        H2O2_30min=runs["H2O2"]["snapshots"][1800],H2O2_2h=runs["H2O2"]["snapshots"][7200],H2O2_12h=runs["H2O2"]["snapshots"][43200],
        DeltaO2_5min=runs["O2"]["snapshots"][300],DeltaO2_15min=runs["O2"]["snapshots"][900],DeltaO2_30min=runs["O2"]["snapshots"][1800],
        Gluconate_30min=runs["Gluconate"]["snapshots"][1800],Gluconate_90min=runs["Gluconate"]["snapshots"][5400],Gluconate_4h=runs["Gluconate"]["snapshots"][14400])

    tests=[]
    # Numerical grid convergence at the 30 min oxygen endpoint.
    for dx in cfg["sensitivity"]["grid_dx_um"]:
        r=simulate(geom["cell_size"],dx,10,1800,[1800],trans["O2"],o_amp,o["rate_s_1"],o["shape"],geom); f=r["final"]
        tests.append({"test":"grid","setting":dx,"unit":"um","mean":f.mean(),"min":f.min(),"max":f.max(),"peak_to_peak_uM":(f.max()-f.min())*1000})
    for dt in cfg["sensitivity"]["time_dt_s"]:
        r=simulate(geom["cell_size"],0.05,dt,1800,[1800],trans["O2"],o_amp,o["rate_s_1"],o["shape"],geom); f=r["final"]
        tests.append({"test":"time_step","setting":dt,"unit":"s","mean":f.mean(),"min":f.min(),"max":f.max(),"peak_to_peak_uM":(f.max()-f.min())*1000})
    for spacing in cfg["sensitivity"]["particle_spacing_um"]:
        r=simulate(spacing,0.1,10,1800,[1800],trans["O2"],o_amp,o["rate_s_1"],o["shape"],geom); f=r["final"]
        tests.append({"test":"particle_spacing","setting":spacing,"unit":"um","mean":f.mean(),"min":f.min(),"max":f.max(),"peak_to_peak_uM":(f.max()-f.min())*1000})
    write_csv(RESULTS/"convergence_and_spacing_tests.csv",tests)

    geometry_figure(FIGURES/"Fig_01_geometry.png",runs["H2O2"],geom)
    heatmap_strip(FIGURES/"Fig_02_H2O2_spatial_deviation.png","pH 6 H2O2: spatial field around GCO@AM",runs["H2O2"],snaps["H2O2_s"],"mM")
    heatmap_strip(FIGURES/"Fig_03_O2_spatial_deviation.png","GCO@AM oxygen generation: spatial field",runs["O2"],snaps["O2_s"],"mM")
    heatmap_strip(FIGURES/"Fig_04_gluconate_spatial_deviation.png","GCO@AM D-gluconate: spatial field",runs["Gluconate"],snaps["gluconate_s"],"mM")

    log={"run_utc":datetime.now(timezone.utc).isoformat(),"model":cfg["model_name"],"grid_n":runs["H2O2"]["n"],"dx_um":runs["H2O2"]["dx_um"],
         "cell_um":geom["cell_size"],"source_area_fraction":runs["H2O2"]["source_area_fraction"],
         "max_cell_mean_relative_error":max(v["max_mean_relative_error"] for v in runs.values()),
         "minimum_computed_concentration":min(v["min_concentration"] for v in runs.values()),
         "interpretation":"Cell-average source is calibrated; single-particle absolute flux remains non-identifiable without particle concentration."}
    (RESULTS/"run_log.json").write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(log,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
