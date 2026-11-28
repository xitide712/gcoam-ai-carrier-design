#!/usr/bin/env python3
"""Predict six outputs for a new CSV using the saved GP, RF and XGBoost models."""
import csv,gzip,json,math,sys
from pathlib import Path
import numpy as np
import xgboost as xgb
from train_surrogates import kernel,predict_forest,inverse_y,write_csv,nearest_distance

ROOT=Path(__file__).resolve().parent; MODELS=ROOT/'models'
def main():
    if len(sys.argv)<3: raise SystemExit('Usage: python predict_surrogates.py input.csv output.csv')
    prep=json.loads((MODELS/'preprocessing.json').read_text(encoding='utf-8')); cal=json.loads((MODELS/'gp_uncertainty_calibration.json').read_text(encoding='utf-8')); ad=json.loads((MODELS/'applicability_domain.json').read_text(encoding='utf-8'))
    with Path(sys.argv[1]).open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    X=np.array([[float(r[k]) for k in prep['inputs']] for r in rows])
    for j,k in enumerate(prep['inputs']):
        if k in prep['log10_inputs']: X[:,j]=np.log10(X[:,j])
    X=(X-np.array(prep['x_mean']))/np.array(prep['x_std']); out=[]; cached={}
    training_X=None
    for j,t in enumerate(prep['targets']):
        z=np.load(MODELS/f'gp_{t}.npz'); Ks=kernel(z['X_train'],X,z['ell'],float(z['signal'].item())); means=Ks.T@z['alpha']; v=np.linalg.solve(z['L'],Ks); sds=np.sqrt(np.maximum(float(z['signal'].item())**2+float(z['noise'].item())**2-(v*v).sum(0),1e-12))
        if training_X is None: training_X=z['X_train'].copy()
        with gzip.open(MODELS/f'random_forest_{t}.json.gz','rt',encoding='utf-8') as f: forest=json.load(f)
        rf_pred=predict_forest(forest,X)[:,0]
        booster=xgb.Booster(); booster.load_model(MODELS/f'xgboost_{t}.json'); xgb_pred=booster.predict(xgb.DMatrix(X))
        cached[t]=(means,sds,rf_pred,xgb_pred)
    distances=nearest_distance(training_X,X)
    for i,row in enumerate(rows):
        result={'sample_id':row.get('sample_id',f'NEW{i+1:03d}'),'nearest_training_distance':float(distances[i]),'inside_applicability_domain':int(distances[i]<=ad['cv_distance_95th_percentile'])}
        for j,t in enumerate(prep['targets']):
            means,sds,rf_pred,xgb_pred=cached[t]; mean=float(means[i])*prep['z_std'][j]+prep['z_mean'][j]; sd=float(sds[i])*prep['z_std'][j]; q=cal[t]; spec=prep['target_transforms'][t]
            result[f'{t}_gp']=float(inverse_y(np.array([mean]),spec)[0]); result[f'{t}_gp_lo95']=float(inverse_y(np.array([mean-q*sd]),spec)[0]); result[f'{t}_gp_hi95']=float(inverse_y(np.array([mean+q*sd]),spec)[0])
            rz=float(rf_pred[i])*prep['z_std'][j]+prep['z_mean'][j]; result[f'{t}_rf']=float(inverse_y(np.array([rz]),spec)[0])
            xz=float(xgb_pred[i])*prep['z_std'][j]+prep['z_mean'][j]; result[f'{t}_xgb']=float(inverse_y(np.array([xz]),spec)[0])
        out.append(result)
    write_csv(Path(sys.argv[2]),out)
if __name__=='__main__': main()
