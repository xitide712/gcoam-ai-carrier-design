#!/usr/bin/env python3
"""Quasi-steady 2D biofilm reaction-diffusion model for GCO@AM.

Periodic side boundaries, no-flux substratum, and fixed concentration at the
fluid top. Variable diffusion and first-order biofilm reactions are solved with
a finite-volume matrix-free preconditioned conjugate-gradient method.
"""
from __future__ import annotations
import csv, json, math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent; RESULTS=ROOT/'results'; FIGURES=ROOT/'figures'

def obs(t,a,k,n=1.0): return a*(1-math.exp(-((k*t)**n)))
def obs_rate(t,a,k,n=1.0):
    x=max(k*t,1e-300)
    return a*n*k*x**(n-1)*math.exp(-(x**n)) if t>0 or n<=1 else 0.0
def harmonic(a,b): return 2*a*b/np.maximum(a+b,1e-300)

class System:
    def __init__(self,width,bio,fluid,dx,Dw,ratio,kbio,geom,depth,top,carrier_k=0.0):
        self.nx=max(20,int(round(width/dx))); self.ny=max(20,int(round((bio+fluid)/dx)))
        self.dx=width/self.nx; self.dy=(bio+fluid)/self.ny
        self.x=(np.arange(self.nx)+.5)*self.dx-width/2; self.y=(np.arange(self.ny)+.5)*self.dy
        X,Y=np.meshgrid(self.x,self.y,indexing='xy'); self.bio_mask=Y<bio; yc=bio-depth
        self.head=(X-geom['head_center_x'])**2+(Y-yc)**2<=geom['head_radius']**2
        self.tail=(X>=geom['tail_x_min'])&(X<=geom['tail_x_max'])&(np.abs(Y-yc)<=geom['tail_half_width'])
        self.source=self.tail & ~self.head
        if not self.source.any(): raise ValueError('Grid does not resolve carrier tail')
        D=np.where(self.bio_mask,Dw*ratio,Dw); h=self.dx*1e-6; v=self.dy*1e-6
        ae=harmonic(D,np.roll(D,-1,axis=1))/h**2; aw=np.roll(ae,1,axis=1)
        an=np.zeros_like(D); an[:-1]=harmonic(D[:-1],D[1:])/v**2
        ass=np.zeros_like(D); ass[1:]=an[:-1]
        react=np.where(self.bio_mask,kbio,0.0)+carrier_k*self.source
        diag=ae+aw+an+ass+react; top_coeff=2*D[-1]/v**2; diag[-1]+=top_coeff
        self.ae,self.aw,self.an,self.ass,self.diag=ae,aw,an,ass,diag
        self.boundary_rhs=np.zeros_like(D); self.boundary_rhs[-1]=top_coeff*top
        self.area_fraction=float(self.source.mean()); self.bio= bio
    def apply(self,u):
        out=self.diag*u-self.ae*np.roll(u,-1,axis=1)-self.aw*np.roll(u,1,axis=1)
        out[:-1]-=self.an[:-1]*u[1:]; out[1:]-=self.ass[1:]*u[:-1]
        return out
    def solve(self,source=None,tol=1e-8,maxiter=4000,x0=None):
        b=self.boundary_rhs.copy()
        if source is not None: b+=source
        x=np.zeros_like(b) if x0 is None else x0.copy(); r=b-self.apply(x); z=r/self.diag; p=z.copy(); rz=float(np.sum(r*z)); bnorm=max(float(np.linalg.norm(b)),1e-30)
        converged=False
        for it in range(1,maxiter+1):
            ap=self.apply(p); den=float(np.sum(p*ap)); alpha=rz/den
            x+=alpha*p; r-=alpha*ap
            if float(np.linalg.norm(r))/bnorm<tol: converged=True; break
            z=r/self.diag; rz_new=float(np.sum(r*z)); p=z+(rz_new/rz)*p; rz=rz_new
        return x,{'iterations':it,'converged':converged,'relative_residual':float(np.linalg.norm(r))/bnorm}

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def bio_metrics(sys,h_auc,o_base,o_t,g,thresholds,relative_levels,hypoxia,gthrs,e50,depth):
    b=sys.bio_mask; depth_map=np.broadcast_to(sys.bio-sys.y[:,None],b.shape)
    row={'carrier_depth_um':depth,'H2O2_AUC_mean_mM_h':float(h_auc[b].mean()),'H2O2_AUC_max_mM_h':float(h_auc[b].max()),
         'oxidative_exposure_proxy_mean':float((1-np.exp(-h_auc[b]/e50)).mean()),
         'hypoxic_fraction_baseline':float((o_base[b]<hypoxia).mean()),'hypoxic_fraction_with_GCO':float((o_t[b]<hypoxia).mean()),
         'oxygen_relief_fraction_points':float(((o_base[b]<hypoxia)&(o_t[b]>=hypoxia)).mean()),
         'O2_mean_baseline_mM':float(o_base[b].mean()),'O2_mean_with_GCO_mM':float(o_t[b].mean()),
         'glucose_at_carrier_mM':float(g[sys.source].mean()),
         'source_multiplier_for_max_AUC_0.1':float(.1/max(h_auc[b].max(),1e-30)),
         'source_multiplier_for_mean_AUC_0.1':float(.1/max(h_auc[b].mean(),1e-30))}
    for gthr in gthrs: row[f'glucose_fraction_ge_{gthr:g}_mM']=float((g[b]>=gthr).mean())
    for th in thresholds:
        active=b&(h_auc>=th); row[f'H_AUC_fraction_ge_{th:g}']=float(active[b].mean())
        row[f'H_AUC_max_depth_ge_{th:g}_um']=float(depth_map[active].max()) if active.any() else 0.0
    peak=float(h_auc[b].max())
    for frac in relative_levels:
        active=b&(h_auc>=frac*peak); row[f'H_AUC_relative_coverage_ge_{frac:g}']=float(active[b].mean())
        row[f'H_AUC_relative_max_depth_ge_{frac:g}_um']=float(depth_map[active].max()) if active.any() else 0.0
    return row

def colorize(a,vmin,vmax,c1=(13,71,161),c2=(220,38,38)):
    q=np.clip((a-vmin)/max(vmax-vmin,1e-30),0,1); rgb=np.empty(a.shape+(3,),np.uint8)
    for j in range(3): rgb[...,j]=(c1[j]+q*(c2[j]-c1[j])).astype(np.uint8)
    return rgb
def edge(m): return m&~(np.roll(m,1,0)&np.roll(m,-1,0)&np.roll(m,1,1)&np.roll(m,-1,1))
def panel_figure(path,title,items,label):
    vals=[x[1] for x in items]; vmin=min(float(v.min()) for v in vals); vmax=max(float(v.max()) for v in vals); panels=[]
    for name,a,sys in items:
        rgb=colorize(np.flipud(a),vmin,vmax); outlines=np.flipud(edge(sys.head|sys.tail)); rgb[outlines]=[0,0,0]
        im=Image.fromarray(rgb).resize((360,720),Image.Resampling.BILINEAR); p=Image.new('RGB',(390,775),'white'); p.paste(im,(15,35)); d=ImageDraw.Draw(p)
        total_height=sys.ny*sys.dy; interface_y=35+int((total_height-sys.bio)/total_height*720)
        d.line((15,interface_y,375,interface_y),fill='#FFFFFF',width=2); d.text((18,interface_y+3),'biofilm surface',fill='#FFFFFF')
        d.text((15,8),name,fill='#111827'); d.text((15,755),f'{label}: {a[sys.bio_mask].mean():.4g} | range {a.min():.3g}-{a.max():.3g}',fill='#111827'); panels.append(p)
    out=Image.new('RGB',(390*len(panels),820),'white'); d=ImageDraw.Draw(out); d.text((15,5),title,fill='#111827')
    for i,p in enumerate(panels): out.paste(p,(390*i,30))
    out.save(path)

def build_case(cfg,depth,bio=None,kh=None,hratio=None,dx=None):
    dom=cfg['domain_um']; geom=cfg['carrier_um']; dif=cfg['water_diffusion_m2_s']; ratios=cfg['biofilm_diffusion_ratio']; kin=cfg['biofilm_effective_first_order_s_1']; bd=cfg['boundary']; sol=cfg['solver']
    bio=dom['biofilm_thickness'] if bio is None else bio; dx=dom['dx'] if dx is None else dx; kh=kin['H2O2_decay'] if kh is None else kh; hratio=ratios['H2O2'] if hratio is None else hratio
    common=(dom['width'],bio,dom['fluid_cap'],dx)
    hs=System(*common,dif['H2O2'],hratio,kh,geom,depth,bd['top_H2O2_mol_m3'])
    os=System(*common,dif['O2'],ratios['O2'],kin['O2_consumption'],geom,depth,bd['top_O2_mol_m3'])
    gs=System(*common,dif['glucose'],ratios['glucose'],kin['glucose_consumption'],geom,depth,bd['top_glucose_mol_m3'],cfg['carrier_effective']['GOx_local_first_order_s_1'])
    unit_h,ih=hs.solve(hs.source.astype(float),tol=sol['relative_tolerance'],maxiter=sol['maximum_iterations'])
    base_o,io0=os.solve(tol=sol['relative_tolerance'],maxiter=sol['maximum_iterations'])
    unit_o,io1=os.solve(os.source.astype(float),tol=sol['relative_tolerance'],maxiter=sol['maximum_iterations'])
    g,ig=gs.solve(tol=sol['relative_tolerance'],maxiter=sol['maximum_iterations'])
    return hs,os,gs,unit_h,base_o,unit_o,g,[ih,io0,io1,ig]

def main():
    cfg=json.loads((ROOT/'model_config.json').read_text(encoding='utf-8')); RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    m=cfg['metrics']; cal=cfg['zero_dimensional_calibration']; ref=cfg['carrier_effective']['reference_tail_area_fraction']; rows=[]; fields={}; allinfo=[]; hitems=[]; baseline_bio_masks={}; baseline_systems={}
    for depth in cfg['carrier_um']['depths_from_surface']:
        hs,os,gs,uh,ob,uo,g,infos=build_case(cfg,depth); allinfo+=infos
        hcal=cal['H2O2_pH6']; ocal=cal['DeltaO2_GCO']; h_auc=uh*(obs(m['H2O2_exposure_time_s'],hcal['amplitude_mol_m3'],hcal['rate_s_1'],hcal['shape'])/ref)/3600
        osource=obs_rate(m['oxygen_evaluation_time_s'],ocal['amplitude_mol_m3'],ocal['rate_s_1'],ocal['shape'])/ref; ot=ob+uo*osource
        row=bio_metrics(hs,h_auc,ob,ot,g,m['H2O2_AUC_thresholds_mM_h'],m['relative_AUC_levels'],m['hypoxia_threshold_mol_m3'],m['glucose_thresholds_mol_m3'],m['oxidative_exposure_E50_mM_h'],depth); rows.append(row)
        tag=str(depth).replace('.','p'); fields[f'H_AUC_depth_{tag}']=h_auc; fields[f'O_base_depth_{tag}']=ob; fields[f'O_GCO_depth_{tag}']=ot; fields[f'G_depth_{tag}']=g; hitems.append((f'depth={depth:g} um',h_auc,hs))
        baseline_bio_masks[depth]=hs.bio_mask.copy()
        baseline_systems[depth]=(hs,os,gs)
    write_csv(RESULTS/'depth_comparison_metrics.csv',rows)
    fields['x_um']=hs.x; fields['y_um']=hs.y; fields['biofilm_mask']=hs.bio_mask; np.savez_compressed(RESULTS/'V2_fields.npz',**fields)
    panel_figure(FIGURES/'Fig_01_H2O2_AUC_by_depth.png','H2O2 two-hour exposure versus carrier penetration depth',hitems,'mean mM h')
    mid=cfg['carrier_um']['depths_from_surface'][1]; tag=str(mid).replace('.','p'); mid_hs,mid_os,mid_gs=baseline_systems[mid]; panel_figure(FIGURES/'Fig_02_O2_relief_middepth.png','Oxygen field at 15 min',[("baseline",fields[f'O_base_depth_{tag}'],mid_os),("with GCO@AM",fields[f'O_GCO_depth_{tag}'],mid_os)],'mean mM')
    panel_figure(FIGURES/'Fig_03_glucose_middepth.png','Steady glucose field with biofilm consumption',[("GCO@AM mid-depth",fields[f'G_depth_{tag}'],mid_gs)],'mean mM')

    sens=[]
    for bio in cfg['sensitivity']['biofilm_thickness_um']:
        depth=min(bio/2,bio-1); hs,os,gs,uh,ob,uo,g,infos=build_case(cfg,depth,bio=bio,dx=.25); allinfo+=infos; hcal=cal['H2O2_pH6']; auc=uh*(obs(m['H2O2_exposure_time_s'],hcal['amplitude_mol_m3'],hcal['rate_s_1'])/ref)/3600
        sens.append({'test':'biofilm_thickness','value':bio,'unit':'um','H_AUC_mean_mM_h':auc[hs.bio_mask].mean(),'H_AUC_ge_0.1_fraction':(auc[hs.bio_mask]>=.1).mean(),'glucose_fraction_ge_10mM':(g[gs.bio_mask]>=10).mean()})
    for kh in cfg['sensitivity']['H2O2_decay_s_1']:
        hs,os,gs,uh,ob,uo,g,infos=build_case(cfg,25,kh=kh,dx=.25); allinfo+=infos; hcal=cal['H2O2_pH6']; auc=uh*(obs(m['H2O2_exposure_time_s'],hcal['amplitude_mol_m3'],hcal['rate_s_1'])/ref)/3600
        sens.append({'test':'H2O2_decay','value':kh,'unit':'s^-1','H_AUC_mean_mM_h':auc[hs.bio_mask].mean(),'H_AUC_ge_0.1_fraction':(auc[hs.bio_mask]>=.1).mean(),'glucose_fraction_ge_10mM':''})
    for ratio in cfg['sensitivity']['H2O2_diffusion_ratio']:
        hs,os,gs,uh,ob,uo,g,infos=build_case(cfg,25,hratio=ratio,dx=.25); allinfo+=infos; hcal=cal['H2O2_pH6']; auc=uh*(obs(m['H2O2_exposure_time_s'],hcal['amplitude_mol_m3'],hcal['rate_s_1'])/ref)/3600
        sens.append({'test':'H2O2_diffusion_ratio','value':ratio,'unit':'-','H_AUC_mean_mM_h':auc[hs.bio_mask].mean(),'H_AUC_ge_0.1_fraction':(auc[hs.bio_mask]>=.1).mean(),'glucose_fraction_ge_10mM':''})
    mid_auc=fields[f'H_AUC_depth_{str(mid).replace(".","p")}']; mid_bio=baseline_bio_masks[mid]
    for mult in cfg['sensitivity']['effective_source_multiplier']:
        scaled=mid_auc*mult
        sens.append({'test':'effective_source_multiplier','value':mult,'unit':'x','H_AUC_mean_mM_h':scaled[mid_bio].mean(),'H_AUC_ge_0.1_fraction':(scaled[mid_bio]>=.1).mean(),'glucose_fraction_ge_10mM':''})
    write_csv(RESULTS/'sensitivity_results.csv',sens)
    log={'run_utc':datetime.now(timezone.utc).isoformat(),'model':cfg['model_name'],'all_linear_solves_converged':all(i['converged'] for i in allinfo),'maximum_relative_residual':max(i['relative_residual'] for i in allinfo),'maximum_iterations_used':max(i['iterations'] for i in allinfo),'negative_field_count':int(sum(np.count_nonzero(v< -1e-10) for k,v in fields.items() if isinstance(v,np.ndarray) and v.dtype!=bool and v.ndim==2)),'warning':'Exposure proxy is not a measured killing probability; effective reaction constants are sensitivity priors.'}
    (RESULTS/'run_log.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(log,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
