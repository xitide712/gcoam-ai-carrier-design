#!/usr/bin/env python3
"""Generate a maximin LHS and run 256 GCO@AM biofilm V2 simulations."""
from __future__ import annotations
import csv, copy, importlib.util, json, math, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; FIG=ROOT/'figures'
V2_DIR=ROOT.parent/'GCOAM_生物膜耦合模型_V2'

def load_v2():
    path=V2_DIR/'run_biofilm_coupled_v2.py'; spec=importlib.util.spec_from_file_location('gcoam_v2',path)
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot load V2 solver: {path}')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def lhs_candidate(n,d,rng):
    x=np.empty((n,d))
    for j in range(d): x[:,j]=(rng.permutation(n)+rng.random(n))/n
    return x
def min_pair_distance(x):
    best=float('inf')
    for i in range(len(x)-1):
        dist=np.sum((x[i+1:]-x[i])**2,axis=1); best=min(best,float(dist.min()))
    return math.sqrt(best)
def maximin_lhs(n,d,candidates,seed):
    rng=np.random.default_rng(seed); best=None
    for _ in range(candidates):
        x=lhs_candidate(n,d,rng); score=min_pair_distance(x)
        if best is None or score>best[0]: best=(score,x)
    return best
def transform(u,spec):
    lo,hi=spec['low'],spec['high']
    if spec['scale']=='log10': return 10**(math.log10(lo)+u*(math.log10(hi)-math.log10(lo)))
    return lo+u*(hi-lo)
def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run_one(v2,base_cfg,p,dx,tol):
    cfg=copy.deepcopy(base_cfg); cfg['solver']['relative_tolerance']=tol
    cfg['biofilm_diffusion_ratio'].update({'H2O2':p['H2O2_diffusion_ratio'],'O2':p['O2_diffusion_ratio'],'glucose':p['glucose_diffusion_ratio']})
    cfg['biofilm_effective_first_order_s_1'].update({'H2O2_decay':p['H2O2_decay_s_1'],'O2_consumption':p['O2_consumption_s_1'],'glucose_consumption':p['glucose_consumption_s_1']})
    cfg['carrier_effective']['GOx_local_first_order_s_1']=base_cfg['carrier_effective']['GOx_local_first_order_s_1']*p['GOx_activity_multiplier']
    bio=p['biofilm_thickness_um']; depth=max(dx,min(bio-dx,bio*p['carrier_depth_fraction']))
    hs,os,gs,uh,ob,uo,g,infos=v2.build_case(cfg,depth,bio=bio,dx=dx)
    m=cfg['metrics']; cal=cfg['zero_dimensional_calibration']; ref=cfg['carrier_effective']['reference_tail_area_fraction']; mult=p['effective_source_multiplier']
    hc=cal['H2O2_pH6']; oc=cal['DeltaO2_GCO']; auc=uh*(v2.obs(m['H2O2_exposure_time_s'],hc['amplitude_mol_m3'],hc['rate_s_1'],hc['shape'])/ref)*mult/3600
    osrc=v2.obs_rate(m['oxygen_evaluation_time_s'],oc['amplitude_mol_m3'],oc['rate_s_1'],oc['shape'])/ref*mult; ot=ob+uo*osrc; b=hs.bio_mask
    hmax=float(auc[b].max()); rel50=float((auc[b]>=.5*hmax).mean()); hyp0=float((ob[b]<m['hypoxia_threshold_mol_m3']).mean()); hyp=float((ot[b]<m['hypoxia_threshold_mol_m3']).mean())
    hfrac=float((auc[b]>=.1).mean()); g10=float((g[b]>=10).mean()); gcarrier=float(g[gs.source].mean())
    exposure_proxy=float((1-np.exp(-auc[b]/m['oxidative_exposure_E50_mM_h'])).mean())
    feasible=int(gcarrier>=1 and np.isfinite(hmax) and all(i['converged'] for i in infos))
    return {'carrier_depth_um':depth,'H_AUC_mean_mM_h':float(auc[b].mean()),'H_AUC_max_mM_h':hmax,'H_AUC_fraction_ge_0.1':hfrac,
            'H_relative50_coverage':rel50,'oxidative_exposure_proxy':exposure_proxy,'hypoxic_fraction_baseline':hyp0,'hypoxic_fraction_after':hyp,
            'hypoxia_relief_points':hyp0-hyp,'O2_mean_baseline_mM':float(ob[b].mean()),'O2_mean_after_mM':float(ot[b].mean()),
            'glucose_mean_mM':float(g[b].mean()),'glucose_at_carrier_mM':gcarrier,'glucose_fraction_ge_10mM':g10,
            'solver_all_converged':int(all(i['converged'] for i in infos)),'solver_max_residual':max(i['relative_residual'] for i in infos),
            'solver_max_iterations':max(i['iterations'] for i in infos),'feasible_numeric_and_glucose':feasible}

def hist_figure(path,design,names):
    W,H=1200,600; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    for idx,name in enumerate(names):
        col,row=idx%5,idx//5; x0=20+col*236; y0=35+row*280; vals=np.array([r[name] for r in design],float)
        if name in {'effective_source_multiplier','H2O2_decay_s_1','O2_consumption_s_1','glucose_consumption_s_1'}: vals=np.log10(vals); suffix=' (log10)'
        else: suffix=''
        counts,_=np.histogram(vals,bins=10); mx=max(counts)
        d.text((x0,y0-22),name+suffix,fill='#111827')
        for j,c in enumerate(counts):
            bh=180*c/mx; d.rectangle((x0+j*20,y0+190-bh,x0+j*20+15,y0+190),fill='#2563EB')
        d.text((x0,y0+200),f'{min(vals):.3g} to {max(vals):.3g}',fill='#374151')
    im.save(path)
def correlation_figure(path,u,names):
    corr=np.corrcoef(u,rowvar=False); n=len(names); cell=75; im=Image.new('RGB',(190+n*cell,120+n*cell),'white'); d=ImageDraw.Draw(im)
    for i,name in enumerate(names): d.text((190+i*cell,20),str(i+1),fill='#111827'); d.text((5,90+i*cell),f'{i+1} {name[:22]}',fill='#111827')
    for i in range(n):
        for j in range(n):
            v=corr[i,j]; color=(int(255*(1-max(v,0))),int(255*(1-abs(v))),int(255*(1-max(-v,0))))
            x=190+j*cell; y=70+i*cell; d.rectangle((x,y,x+cell-2,y+cell-2),fill=color); d.text((x+14,y+28),f'{v:.2f}',fill='black')
    im.save(path)
def outcome_figure(path,rows):
    W,H=900,650; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); l,t,r,b=90,50,35,80; pw=W-l-r; ph=H-t-b
    xs=np.array([x['hypoxia_relief_points'] for x in rows]); ys=np.log10([x['H_AUC_mean_mM_h'] for x in rows]); cs=np.log10([x['effective_source_multiplier'] for x in rows])
    xmin,xmax=float(xs.min()),float(xs.max()); ymin,ymax=float(ys.min()),float(ys.max())
    d.text((250,15),'Batch outcomes: oxygen relief vs mean H2O2 exposure',fill='#111827'); d.line((l,t+ph,l+pw,t+ph),fill='black',width=2); d.line((l,t,l,t+ph),fill='black',width=2)
    for x,y,c in zip(xs,ys,cs):
        px=l+(x-xmin)/max(xmax-xmin,1e-12)*pw; py=t+ph-(y-ymin)/max(ymax-ymin,1e-12)*ph; red=int(60+195*c/3); blue=255-red//2; d.ellipse((px-3,py-3,px+3,py+3),fill=(red,60,blue))
    d.text((l+250,H-30),'Hypoxia relief (fraction points)',fill='#111827'); d.text((5,t+ph//2),'log10 mean H2O2 AUC',fill='#111827')
    im.save(path)

def main():
    started=time.time(); cfg=json.loads((ROOT/'batch_config.json').read_text(encoding='utf-8')); v2=load_v2(); base=json.loads((V2_DIR/'model_config.json').read_text(encoding='utf-8')); OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    names=list(cfg['parameters']); score,u=maximin_lhs(cfg['n_samples'],len(names),cfg['lhs_candidates'],cfg['random_seed']); design=[]
    for i,row in enumerate(u):
        p={'sample_id':f'S{i+1:03d}'}; p.update({name:transform(row[j],cfg['parameters'][name]) for j,name in enumerate(names)}); design.append(p)
    write_csv(OUT/'design_matrix.csv',design)
    outputs=[]
    for i,p in enumerate(design):
        result=run_one(v2,base,p,cfg['batch_dx_um'],cfg['batch_solver_tolerance']); result={'sample_id':p['sample_id'],**result}; outputs.append(result)
        if (i+1)%16==0: print(f'completed {i+1}/{len(design)}',flush=True)
    modeling=[{**p,**{k:v for k,v in o.items() if k!='sample_id'}} for p,o in zip(design,outputs)]; write_csv(OUT/'simulation_outputs.csv',outputs); write_csv(OUT/'modeling_dataset.csv',modeling)

    # Validate eight cases spanning the primary exposure outcome.
    order=np.argsort([r['H_AUC_mean_mM_h'] for r in outputs]); picks=sorted(set(int(order[round(q*(len(order)-1))]) for q in np.linspace(0,1,cfg['validation_cases'])))
    val=[]
    for idx in picks:
        coarse=outputs[idx]; fine=run_one(v2,base,design[idx],cfg['validation_dx_um'],1e-8)
        row={'sample_id':design[idx]['sample_id']}
        for key in ['H_AUC_mean_mM_h','H_AUC_max_mM_h','hypoxia_relief_points','glucose_at_carrier_mM']:
            row[f'coarse_{key}']=coarse[key]; row[f'fine_{key}']=fine[key]; row[f'relative_error_{key}']=abs(coarse[key]-fine[key])/max(abs(fine[key]),1e-12)
        val.append(row)
    write_csv(OUT/'high_resolution_validation.csv',val)
    hist_figure(FIG/'Fig_01_parameter_distributions.png',design,names); correlation_figure(FIG/'Fig_02_design_correlation.png',u,names); outcome_figure(FIG/'Fig_03_batch_outcomes.png',modeling)
    corr=np.corrcoef(u,rowvar=False); maxcorr=float(np.max(np.abs(corr-np.eye(len(names))))); maxerr=max(max(v for k,v in row.items() if k.startswith('relative_error_')) for row in val)
    metadata={'created_utc':datetime.now(timezone.utc).isoformat(),'design_name':cfg['design_name'],'samples':len(design),'dimensions':len(names),'seed':cfg['random_seed'],'lhs_candidates':cfg['lhs_candidates'],'maximin_min_distance':score,'maximum_absolute_input_correlation':maxcorr,'batch_dx_um':cfg['batch_dx_um'],'validation_dx_um':cfg['validation_dx_um'],'validation_cases':len(val),'maximum_validation_relative_error':maxerr,'all_batch_runs_converged':all(r['solver_all_converged']==1 for r in outputs),'runtime_seconds':time.time()-started}
    (OUT/'sampling_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(metadata,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
