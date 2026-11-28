from __future__ import annotations

import argparse, csv, json, math
from pathlib import Path
import numpy as np


def clip01(value): return float(np.clip(value, 0.0, 1.0))
def percentile_ci(values, alpha=0.05): return tuple(float(x) for x in np.quantile(values, [alpha/2, 1-alpha/2]))


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows: return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def ols_line(x, y):
    matrix = np.column_stack([np.ones(len(x)), x]); intercept, slope = np.linalg.lstsq(matrix, y, rcond=None)[0]
    pred = intercept + slope*x; ss_res = float(np.sum((y-pred)**2)); ss_tot = float(np.sum((y-np.mean(y))**2))
    return float(intercept), float(slope), 1-ss_res/ss_tot if ss_tot > 0 else float("nan")


def grouped(rows, key, value_key):
    return {item: np.array([float(r[value_key]) for r in rows if r[key] == item]) for item in sorted({r[key] for r in rows})}


def bootstrap_hemolysis(rows, rng, iterations, threshold):
    neg = np.array([float(r["absorbance"]) for r in rows if r["role"] == "negative_control"])
    pos = np.array([float(r["absorbance"]) for r in rows if r["role"] == "positive_control"])
    concentrations = sorted({float(r["concentration_ug_ml"]) for r in rows if r["role"] == "sample"})
    output, means = [], []
    for concentration in concentrations:
        selected = [r for r in rows if r["role"] == "sample" and float(r["concentration_ug_ml"]) == concentration]
        values = np.array([float(r["absorbance"]) for r in selected]); estimate = (values.mean()-neg.mean())/(pos.mean()-neg.mean())*100
        boot = np.empty(iterations)
        for i in range(iterations):
            n = rng.choice(neg, len(neg), replace=True).mean(); p = rng.choice(pos, len(pos), replace=True).mean(); s = rng.choice(values, len(values), replace=True).mean()
            boot[i] = (s-n)/(p-n)*100
        low, high = percentile_ci(boot); means.append(float(estimate))
        reported = [float(r["hemolysis_percent_source"]) for r in selected if r.get("hemolysis_percent_source", "") != ""]
        output.append({"concentration_ug_ml":concentration,"n_technical_replicates":len(values),"hemolysis_mean_pct":float(estimate),"source_exported_mean_pct":float(np.mean(reported)) if reported else "","ci95_low_pct":low,"ci95_high_pct":high,"pass_upper_ci_le_5pct":bool(high<=threshold),"source_id":selected[0]["source_id"],"evidence_quality":selected[0]["quality_flag"]})
    intercept, slope, r2 = ols_line(np.array(concentrations), np.array(means))
    return output, {"descriptive_ols_intercept":intercept,"descriptive_ols_slope_per_ug_ml":slope,"descriptive_ols_r2":r2}


def bootstrap_mtt(rows, rng, iterations, threshold):
    control = np.array([float(r["absorbance"]) for r in rows if float(r["concentration_ug_ml"]) == 0])
    concentrations = sorted({float(r["concentration_ug_ml"]) for r in rows}); output, means = [], []
    for concentration in concentrations:
        selected = [r for r in rows if float(r["concentration_ug_ml"]) == concentration]
        values = np.array([float(r["absorbance"]) for r in selected])
        source_viability = np.array([float(r["viability_percent_source"]) for r in selected if r.get("viability_percent_source", "") != ""])
        estimate = source_viability.mean() if len(source_viability) == len(values) else values.mean()/control.mean()*100
        boot = np.empty(iterations)
        for i in range(iterations):
            boot[i] = rng.choice(source_viability,len(source_viability),replace=True).mean() if len(source_viability) == len(values) else rng.choice(values,len(values),replace=True).mean()/rng.choice(control,len(control),replace=True).mean()*100
        low, high = percentile_ci(boot); means.append(float(estimate))
        output.append({"concentration_ug_ml":concentration,"n_technical_replicates":len(values),"viability_recomputed_mean_pct":float(estimate),"ci95_low_pct":low,"ci95_high_pct":high,"pass_lower_ci_ge_80pct":bool(low>=threshold),"project_reported_mean_pct":float(selected[0]["viability_percent_project_mean"]),"source_id":selected[0]["source_id"],"evidence_quality":selected[0]["quality_flag"]})
    intercept, slope, r2 = ols_line(np.array(concentrations), np.array(means))
    return output, {"descriptive_ols_intercept":intercept,"descriptive_ols_slope_per_ug_ml":slope,"descriptive_ols_r2":r2,"normalization":"Direct Origin-exported viability percentages used; raw OD retained for audit."}


def recovery_score(control, hypoxia, treatment, direction):
    denominator = (hypoxia-control) if direction == "lower_is_better" else (control-hypoxia)
    numerator = (hypoxia-treatment) if direction == "lower_is_better" else (treatment-hypoxia)
    return clip01(numerator/denominator) if denominator else 0.0


def bootstrap_inflammation(rows, rng, iterations):
    output, boots = [], {"GC@AM":[], "GCO@AM":[]}
    for marker in sorted({r["marker"] for r in rows}):
        block = [r for r in rows if r["marker"] == marker]; direction = block[0]["direction"]; groups = grouped(block,"group","value")
        for treatment in ("GC@AM","GCO@AM"):
            estimate = recovery_score(groups["Control"].mean(),groups["Hypoxia"].mean(),groups[treatment].mean(),direction); boot=np.empty(iterations)
            for i in range(iterations):
                c=rng.choice(groups["Control"],len(groups["Control"]),replace=True).mean(); h=rng.choice(groups["Hypoxia"],len(groups["Hypoxia"]),replace=True).mean(); t=rng.choice(groups[treatment],len(groups[treatment]),replace=True).mean(); boot[i]=recovery_score(c,h,t,direction)
            low,high=percentile_ci(boot); boots[treatment].append(boot)
            output.append({"marker":marker,"direction":direction,"treatment":treatment,"control_mean":float(groups["Control"].mean()),"hypoxia_mean":float(groups["Hypoxia"].mean()),"treatment_mean":float(groups[treatment].mean()),"recovery_clipped_0_1":estimate,"ci95_low":low,"ci95_high":high,"source_id":block[0]["source_id"],"evidence_quality":block[0]["quality_flag"]})
    composites={}
    for treatment, arrays in boots.items():
        distribution=np.mean(np.vstack(arrays),axis=0); observed=float(np.mean([r["recovery_clipped_0_1"] for r in output if r["treatment"]==treatment])); composites[treatment]=observed; composites[treatment+"_ci95"]=list(percentile_ci(distribution))
    return output,{"composite_recovery_equal_weight":composites}


def js_similarity(p,q):
    p=p.astype(float)/p.sum(); q=q.astype(float)/q.sum(); m=(p+q)/2
    divergence=.5*(float(np.sum(np.where(p>0,p*np.log(p/m),0)))+float(np.sum(np.where(q>0,q*np.log(q/m),0))))
    return clip01(1-math.sqrt(max(0,divergence/math.log(2))))


def flow_summary(rows):
    keys=["q1_pct","q2_pct","q3_pct","q4_pct"]; c=next(r for r in rows if r["group"]=="C"); control=np.array([float(c[k]) for k in keys]); output=[]
    for row in rows:
        output.append({"group":row["group"],**{k:float(row[k]) for k in keys},"similarity_to_C":js_similarity(np.array([float(row[k]) for k in keys]),control),"source_id":row["source_id"],"evidence_use":"descriptive_only_no_replicates_no_quadrant_semantics"})
    gco=next(r for r in output if r["group"]=="GCO")
    return output,{"gco_similarity_to_control":gco["similarity_to_C"],"model_note":"Q1-Q4 semantics unconfirmed; auxiliary similarity only."}


def svg_line(path,title,x,y,low,high,threshold,xlabel,ylabel):
    w,h,l,r,t,b=900,520,90,40,65,75; xmin,xmax=min(x),max(x); ymin=min(0,min(low),threshold); ymax=max(max(high),threshold)*1.12
    px=lambda v:l+(v-xmin)/max(1e-12,xmax-xmin)*(w-l-r); py=lambda v:h-b-(v-ymin)/max(1e-12,ymax-ymin)*(h-t-b)
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="100%" height="100%" fill="white"/><text x="450" y="34" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{title}</text>']
    for i in range(6):
        v=ymin+i*(ymax-ymin)/5; yy=py(v); p += [f'<line x1="{l}" y1="{yy}" x2="{w-r}" y2="{yy}" stroke="#E6EAF0"/>',f'<text x="{l-12}" y="{yy+5}" text-anchor="end" font-family="Arial" font-size="13">{v:.1f}</text>']
    ty=py(threshold); p.append(f'<line x1="{l}" y1="{ty}" x2="{w-r}" y2="{ty}" stroke="#C00000" stroke-width="2" stroke-dasharray="8 6"/>'); p.append('<polyline points="'+" ".join(f"{px(a):.1f},{py(v):.1f}" for a,v in zip(x,y))+'" fill="none" stroke="#4472C4" stroke-width="3"/>')
    for a,v,lo,hi in zip(x,y,low,high): p += [f'<line x1="{px(a)}" y1="{py(lo)}" x2="{px(a)}" y2="{py(hi)}" stroke="#4472C4" stroke-width="2"/>',f'<circle cx="{px(a)}" cy="{py(v)}" r="5" fill="#1F4E78"/>',f'<text x="{px(a)}" y="{h-b+24}" text-anchor="middle" font-family="Arial" font-size="13">{a:g}</text>']
    p += [f'<line x1="{l}" y1="{h-b}" x2="{w-r}" y2="{h-b}" stroke="#333"/><line x1="{l}" y1="{t}" x2="{l}" y2="{h-b}" stroke="#333"/><text x="450" y="500" text-anchor="middle" font-family="Arial" font-size="15">{xlabel}</text><text transform="translate(24 260) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="15">{ylabel}</text></svg>']
    path.write_text("".join(p),encoding="utf-8")


def svg_bar(path,title,labels,values):
    w,h,l,r,t,b=900,520,90,40,65,110; step=(w-l-r)/len(labels); bw=step*.58
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="100%" height="100%" fill="white"/><text x="450" y="34" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{title}</text>']
    for i in range(6):
        v=i/5; yy=h-b-v*(h-t-b); p += [f'<line x1="{l}" y1="{yy}" x2="{w-r}" y2="{yy}" stroke="#E6EAF0"/>',f'<text x="{l-12}" y="{yy+5}" text-anchor="end" font-family="Arial" font-size="13">{v:.1f}</text>']
    for i,(label,value) in enumerate(zip(labels,values)):
        x=l+i*step+(step-bw)/2; y=h-b-clip01(value)*(h-t-b); p += [f'<rect x="{x}" y="{y}" width="{bw}" height="{h-b-y}" fill="#4472C4"/>',f'<text x="{x+bw/2}" y="{y-8}" text-anchor="middle" font-family="Arial" font-size="13">{value:.3f}</text>',f'<text x="{x+bw/2}" y="{h-b+25}" text-anchor="middle" font-family="Arial" font-size="12">{label}</text>']
    p.append(f'<line x1="{l}" y1="{h-b}" x2="{w-r}" y2="{h-b}" stroke="#333"/><line x1="{l}" y1="{t}" x2="{l}" y2="{h-b}" stroke="#333"/></svg>'); path.write_text("".join(p),encoding="utf-8")


def run(project_root):
    config=json.loads((project_root/"config"/"model_config.json").read_text(encoding="utf-8")); tables=project_root/"outputs"/"tables"; figures=project_root/"outputs"/"figures"; tables.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(int(config["random_seed"])); iterations=int(config["bootstrap_iterations"]); data=project_root/"data"/"processed"
    hem,hem_model=bootstrap_hemolysis(read_csv(data/"hemolysis_raw.csv"),rng,iterations,float(config["hemolysis_threshold_pct"])); mtt,mtt_model=bootstrap_mtt(read_csv(data/"mtt_raw.csv"),rng,iterations,float(config["viability_threshold_pct"])); inflammation,inflammation_model=bootstrap_inflammation(read_csv(data/"elisa_raw.csv"),rng,iterations); flow,flow_model=flow_summary(read_csv(data/"flow_quadrants.csv"))
    for name,rows in [("hemolysis_model_results.csv",hem),("mtt_model_results.csv",mtt),("inflammation_model_results.csv",inflammation),("flow_descriptive_results.csv",flow)]: write_csv(tables/name,rows)
    scores=np.array([clip01(1-max(r["hemolysis_mean_pct"] for r in hem)/float(config["hemolysis_threshold_pct"])),clip01(min(r["viability_recomputed_mean_pct"] for r in mtt)/100),float(inflammation_model["composite_recovery_equal_weight"]["GCO@AM"]),float(flow_model["gco_similarity_to_control"])]); weights=np.array([config["weights"][k] for k in ("hemolysis","mtt","inflammation","flow")]); weights/=weights.sum(); safety=float(weights@scores); weight_scores=rng.dirichlet(weights*float(config["weight_sensitivity_concentration"]),size=iterations)@scores; hard_pass=bool(all(r["pass_upper_ci_le_5pct"] for r in hem) and all(r["pass_lower_ci_ge_80pct"] for r in mtt))
    modules=[{"module_id":"S1","module":"Hemolysis","status":"trained_descriptive","hard_gate_result":all(r["pass_upper_ci_le_5pct"] for r in hem),"evidence_note":"direct_origin_csv","source_id":"SRC-S14"},{"module_id":"S2","module":"MTT","status":"trained_descriptive","hard_gate_result":all(r["pass_lower_ci_ge_80pct"] for r in mtt),"evidence_note":"direct_origin_csv","source_id":"SRC-S13"},{"module_id":"S3","module":"Flow quadrants","status":"descriptive_only","hard_gate_result":"","evidence_note":"semantics_and_replicates_missing","source_id":"SRC-S07;SRC-S08;SRC-S09;SRC-S10"},{"module_id":"S4","module":"Inflammation","status":"trained_descriptive","hard_gate_result":"","evidence_note":"preview_transcription_n3","source_id":"SRC-S03;SRC-S04;SRC-S05;SRC-S06"}]; write_csv(tables/"module_status.csv",modules)
    summary={"model_version":"1.2-final","hard_safety_pass":hard_pass,"safety_score_v1":safety,"safety_score_weight_sensitivity_ci95":list(percentile_ci(weight_scores)),"evidence_level":"PARTIAL","subscores":dict(zip(("hemolysis_margin","mtt_viability","inflammation_recovery","flow_similarity_auxiliary"),map(float,scores))),"weights":dict(zip(("hemolysis","mtt","inflammation","flow"),map(float,weights))),"hemolysis_model":hem_model,"mtt_model":mtt_model,"inflammation_model":inflammation_model,"flow_model":flow_model,"scope_warning":"Experimental evidence model, not a population clinical risk model.","provenance_warning":"Hemolysis and MTT use direct Origin CSV exports. ELISA remains preview-transcribed. Histology is retained outside the quantitative model as qualitative evidence."}; (project_root/"outputs"/"safety_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    svg_line(figures/"hemolysis_dose_response.svg","Hemolysis dose response",[r["concentration_ug_ml"] for r in hem],[r["hemolysis_mean_pct"] for r in hem],[r["ci95_low_pct"] for r in hem],[r["ci95_high_pct"] for r in hem],float(config["hemolysis_threshold_pct"]),"Concentration (ug/mL)","Hemolysis (%)"); svg_line(figures/"mtt_viability.svg","MTT viability",[r["concentration_ug_ml"] for r in mtt],[r["viability_recomputed_mean_pct"] for r in mtt],[r["ci95_low_pct"] for r in mtt],[r["ci95_high_pct"] for r in mtt],float(config["viability_threshold_pct"]),"Concentration (ug/mL)","Viability (%)")
    gco=[r for r in inflammation if r["treatment"]=="GCO@AM"]; svg_bar(figures/"inflammation_recovery.svg","GCO@AM inflammation recovery",[r["marker"] for r in gco],[r["recovery_clipped_0_1"] for r in gco]); svg_bar(figures/"flow_similarity.svg","Flow quadrant similarity to C",[r["group"] for r in flow],[r["similarity_to_C"] for r in flow]); return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--project-root",default=str(Path(__file__).resolve().parents[1])); args=parser.parse_args(); result=run(Path(args.project_root).resolve()); print(json.dumps({k:result[k] for k in ("hard_safety_pass","safety_score_v1","evidence_level")},ensure_ascii=False,indent=2))
