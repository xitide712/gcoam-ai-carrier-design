#!/usr/bin/env python3
"""Freeze accepted 286-row models and their new Pareto candidate set."""
import csv, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent; RES=ROOT/'results'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def main():
    model=OUT/'GCOAM_代理模型训练_主动学习V2'/'models'; opt=OUT/'GCOAM_多目标优化与Pareto筛选_主动学习V2'; v2=OUT/'GCOAM_生物膜耦合模型_V2'
    paths=[OUT/'GCOAM_外部验证与闭环更新'/'data'/'modeling_dataset_augmented_286.csv',opt/'optimization_config.json',opt/'results'/'selected_candidates.csv',opt/'results'/'v2_revalidation_queue.csv',v2/'run_biofilm_coupled_v2.py',v2/'model_config.json']
    paths+=list(model.glob('gp_*.npz'))+[p for p in model.glob('random_forest_*.json.gz') if p.name!='random_forest_model.json.gz']+[p for p in model.glob('xgboost_*.json') if p.name!='xgboost_hyperparameters.json']
    rows=[{'relative_path_from_outputs':p.relative_to(OUT).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(paths,key=str)]
    RES.mkdir(exist_ok=True); payload={'frozen_utc':datetime.now(timezone.utc).isoformat(),'checkpoint':'accepted 286-row model before final Pareto V2 validation','file_count':len(rows),'files':rows}
    (RES/'updated_baseline_manifest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    with (RES/'updated_baseline_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({'file_count':len(rows),'manifest':str(RES/'updated_baseline_manifest.json')},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
