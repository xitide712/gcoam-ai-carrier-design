#!/usr/bin/env python3
"""Create empirical CV calibration factors for final GP prediction intervals."""
import csv,json
from pathlib import Path
import numpy as np
from train_surrogates import transform_y,inverse_y,write_csv

ROOT=Path(__file__).resolve().parent; cfg=json.loads((ROOT/'training_config.json').read_text(encoding='utf-8'))
path=ROOT/'results'/'cross_validated_predictions.csv'
with path.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
for r in rows:
    numeric=['actual','gp_pred','gp_lo95','gp_hi95','gp_std_transformed','rf_pred','rf_tree_std_transformed','nearest_train_distance']
    if 'xgb_pred' in r: numeric.append('xgb_pred')
    for k in numeric: r[k]=float(r[k])
cal=[]
for target,spec in cfg['targets'].items():
    rr=[r for r in rows if r['target']==target]
    a=transform_y(np.array([r['actual'] for r in rr]),spec); p=transform_y(np.array([r['gp_pred'] for r in rr]),spec); s=np.maximum(np.array([r['gp_std_transformed'] for r in rr]),1e-12)
    score=np.abs(a-p)/s; q=float(np.quantile(score,.95,method='higher'))
    raw=float(np.mean([(r['actual']>=r['gp_lo95'] and r['actual']<=r['gp_hi95']) for r in rr]))
    for r,pm,sd in zip(rr,p,s):
        r['gp_lo95_calibrated']=float(inverse_y(np.array([pm-q*sd]),spec)[0]); r['gp_hi95_calibrated']=float(inverse_y(np.array([pm+q*sd]),spec)[0])
    calibrated=float(np.mean([(r['actual']>=r['gp_lo95_calibrated'] and r['actual']<=r['gp_hi95_calibrated']) for r in rr]))
    cal.append({'target':target,'raw_95_coverage':raw,'calibration_multiplier':q,'calibrated_empirical_coverage':calibrated,'note':'OOF empirical calibration; not an independent external validation'})
for r in rows:
    r.setdefault('gp_lo95_calibrated',''); r.setdefault('gp_hi95_calibrated','')
write_csv(ROOT/'results'/'cross_validated_predictions_calibrated.csv',rows)
write_csv(ROOT/'results'/'gp_uncertainty_calibration.csv',cal)
(ROOT/'models'/'gp_uncertainty_calibration.json').write_text(json.dumps({r['target']:r['calibration_multiplier'] for r in cal},indent=2),encoding='utf-8')
first_target=next(iter(cfg['targets'])); distances=np.array([r['nearest_train_distance'] for r in rows if r['target']==first_target]); ad={'distance_definition':'Euclidean distance in transformed standardized input space to nearest training sample','cv_distance_95th_percentile':float(np.quantile(distances,.95)),'rule':'Flag new designs above this value as outside the empirical applicability domain'}
(ROOT/'models'/'applicability_domain.json').write_text(json.dumps(ad,indent=2),encoding='utf-8')
print(json.dumps(cal,ensure_ascii=False,indent=2))
