#!/usr/bin/env python3
"""Self-contained Gaussian-process and random-forest surrogate training."""
from __future__ import annotations
import csv,gzip,json,math,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent; DATA=ROOT.parent/'GCOAM_外部验证与闭环更新'/'data'/'modeling_dataset_augmented_286.csv'; RES=ROOT/'results'; MODELS=ROOT/'models'; FIG=ROOT/'figures'

def read_data(cfg):
    with DATA.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    X=np.array([[float(r[k]) for k in cfg['inputs']] for r in rows]); Y=np.array([[float(r[k]) for k in cfg['targets']] for r in rows]); ids=[r['sample_id'] for r in rows]
    for j,k in enumerate(cfg['inputs']):
        if k in cfg['log10_inputs']: X[:,j]=np.log10(X[:,j])
    return ids,X,Y,rows
def transform_y(y,spec):
    kind=spec['transform']
    if kind=='log10': return np.log10(np.maximum(y,1e-300))
    if kind=='logit':
        p=np.clip(y,1e-5,1-1e-5); return np.log(p/(1-p))
    if kind=='asinh': return np.arcsinh(y/spec.get('scale',1.0))
    return y.copy()
def inverse_y(z,spec):
    kind=spec['transform']
    if kind=='log10': return 10**z
    if kind=='logit': return 1/(1+np.exp(-np.clip(z,-50,50)))
    if kind=='asinh': return np.maximum(0,np.sinh(z)*spec.get('scale',1.0))
    return z
def standardize_train_test(a,b):
    mean=a.mean(0); std=a.std(0); std=np.where(std<1e-12,1,std); return (a-mean)/std,(b-mean)/std,mean,std
def folds(n,k,seed):
    rng=np.random.default_rng(seed); order=rng.permutation(n); parts=np.array_split(order,k)
    return [(np.setdiff1d(order,test,assume_unique=True),test) for test in parts]
def kernel(X,Z,ell,signal):
    d=((X[:,None,:]-Z[None,:,:])/ell)**2; return signal**2*np.exp(-.5*d.sum(2))
def fit_gp(X,y,rng,candidates):
    corr=[]
    for j in range(X.shape[1]):
        c=np.corrcoef(X[:,j],y)[0,1]; corr.append(abs(c) if np.isfinite(c) else 0)
    corr=np.array(corr); best=None
    settings=[(1.5,0.0,1.0,.05)]
    for _ in range(candidates-1): settings.append((10**rng.uniform(-.25,.65),rng.uniform(0,1.4),10**rng.uniform(-.2,.2),10**rng.uniform(-3,-.35)))
    for base,power,signal,noise in settings:
        ell=np.clip(base/(.35+corr)**power,.2,12); K=kernel(X,X,ell,signal); K.flat[::len(X)+1]+=noise**2+1e-9
        try: L=np.linalg.cholesky(K); alpha=np.linalg.solve(L.T,np.linalg.solve(L,y)); nll=.5*y@alpha+np.log(np.diag(L)).sum()+.5*len(y)*math.log(2*math.pi)
        except np.linalg.LinAlgError: continue
        if best is None or nll<best['nll']: best={'ell':ell,'signal':signal,'noise':noise,'L':L,'alpha':alpha,'nll':float(nll)}
    if best is None: raise RuntimeError('GP factorization failed')
    return best
def predict_gp(model,Xtrain,Xtest):
    Ks=kernel(Xtrain,Xtest,model['ell'],model['signal']); mean=Ks.T@model['alpha']; v=np.linalg.solve(model['L'],Ks)
    var=np.maximum(model['signal']**2+model['noise']**2-(v*v).sum(0),1e-12); return mean,np.sqrt(var)

class TreeBuilder:
    def __init__(self,X,Y,rng,cfg): self.X,self.Y,self.rng,self.cfg=X,Y,rng,cfg; self.importance=np.zeros(X.shape[1])
    def build(self,idx,depth=0):
        vals=self.Y[idx]; value=vals.mean(0).tolist()
        if depth>=self.cfg['max_depth'] or len(idx)<2*self.cfg['minimum_leaf']: return {'v':value}
        parent=float(((vals-vals.mean(0))**2).sum()); best=None
        feats=self.rng.choice(self.X.shape[1],min(self.cfg['features_per_split'],self.X.shape[1]),replace=False)
        for f in feats:
            x=self.X[idx,f]; qs=np.unique(np.quantile(x,np.linspace(.1,.9,self.cfg['threshold_candidates'])))
            for th in qs:
                mask=x<=th; nl=int(mask.sum()); nr=len(idx)-nl
                if nl<self.cfg['minimum_leaf'] or nr<self.cfg['minimum_leaf']: continue
                yl=vals[mask]; yr=vals[~mask]; loss=float(((yl-yl.mean(0))**2).sum()+((yr-yr.mean(0))**2).sum()); gain=parent-loss
                if best is None or gain>best[0]: best=(gain,int(f),float(th),idx[mask],idx[~mask])
        if best is None or best[0]<=1e-12: return {'v':value}
        gain,f,th,left,right=best; self.importance[f]+=gain
        return {'f':f,'t':th,'l':self.build(left,depth+1),'r':self.build(right,depth+1),'v':value}
def predict_tree(tree,x):
    node=tree
    while 'f' in node: node=node['l'] if x[node['f']]<=node['t'] else node['r']
    return node['v']
def fit_forest(X,Y,seed,cfg,trees):
    rng=np.random.default_rng(seed); forest=[]; imp=np.zeros(X.shape[1]); n=len(X)
    for _ in range(trees):
        idx=rng.integers(0,n,n); builder=TreeBuilder(X,Y,rng,cfg); forest.append(builder.build(idx)); imp+=builder.importance
    imp=imp/max(imp.sum(),1e-30); return {'trees':forest,'importance':imp}
def predict_forest(model,X,return_std=False):
    allp=np.array([np.array([predict_tree(t,x) for x in X]) for t in model['trees']]); return (allp.mean(0),allp.std(0)) if return_std else allp.mean(0)
def metrics(y,p):
    err=p-y; sse=float((err**2).sum()); sst=float(((y-y.mean())**2).sum()); return {'r2':1-sse/sst if sst else 1,'rmse':math.sqrt(float((err**2).mean())),'mae':float(abs(err).mean()),'median_ae':float(np.median(abs(err)))}
def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def nearest_distance(train,test): return np.sqrt(((test[:,None,:]-train[None,:,:])**2).sum(2)).min(1)

def parity_plot(path,preds,target_specs):
    targets=list(target_specs); W,H=1200,420*len(targets); im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    for i,t in enumerate(targets):
        rows=[r for r in preds if r['target']==t]; spec=target_specs[t]; actual=transform_y(np.array([r['actual'] for r in rows]),spec)
        for j,(model,key,color) in enumerate([('GP','gp_pred','#2563EB'),('RF','rf_pred','#DC2626')]):
            pred=transform_y(np.array([r[key] for r in rows]),spec); x0=70+j*580; y0=35+i*420; size=330; lo=min(actual.min(),pred.min()); hi=max(actual.max(),pred.max())
            d.text((x0,y0-22),f'{t} | {model} | {spec["transform"]} scale',fill='#111827'); d.rectangle((x0,y0,x0+size,y0+size),outline='#111827',width=2); d.line((x0,y0+size,x0+size,y0),fill='#6B7280',width=2)
            for a,p in zip(actual,pred):
                px=x0+(a-lo)/max(hi-lo,1e-12)*size; py=y0+size-(p-lo)/max(hi-lo,1e-12)*size; d.ellipse((px-2,py-2,px+2,py+2),fill=color)
    im.save(path)
def importance_plot(path,rows,inputs,targets):
    W=260+100*len(inputs); matrix_h=55*len(targets)*2; H=120+matrix_h+150; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    for j,n in enumerate(inputs): d.text((300+j*100,20),str(j+1),fill='#111827')
    for i,t in enumerate(targets):
        for m,model in enumerate(['GP_inverse_lengthscale','RF_impurity']):
            y=70+(i*2+m)*55; d.text((5,y+17),f'{t[:23]} {"GP" if m==0 else "RF"}',fill='#111827'); vals=[next(r['importance'] for r in rows if r['target']==t and r['model']==model and r['feature']==f) for f in inputs]
            mx=max(vals)
            for j,v in enumerate(vals):
                q=v/max(mx,1e-30); color=(int(255*(1-q)),int(255*(1-q)),255); d.rectangle((260+j*100,y,358+j*100,y+45),fill=color); d.text((275+j*100,y+15),f'{v:.2f}',fill='#111827')
    legend_y=80+matrix_h
    for j,n in enumerate(inputs):
        col=j//5; row=j%5; d.text((20+col*610,legend_y+row*24),f'{j+1}. {n}',fill='#374151')
    im.save(path)

def main():
    started=time.time(); cfg=json.loads((ROOT/'training_config.json').read_text(encoding='utf-8')); ids,Xraw,Yraw,_=read_data(cfg); target_names=list(cfg['targets']); RES.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    split=folds(len(Xraw),cfg['cross_validation']['folds'],cfg['random_seed']); pred_rows=[]; imp_acc={t:np.zeros(Xraw.shape[1]) for t in target_names}; rf_imp={t:np.zeros(Xraw.shape[1]) for t in target_names}; rng=np.random.default_rng(cfg['random_seed'])
    for fold,(tr,te) in enumerate(split,1):
        Xtr,Xte,xmean,xstd=standardize_train_test(Xraw[tr],Xraw[te]); Ztr=np.column_stack([transform_y(Yraw[tr,j],cfg['targets'][t]) for j,t in enumerate(target_names)]); Zte=np.column_stack([transform_y(Yraw[te,j],cfg['targets'][t]) for j,t in enumerate(target_names)])
        zmean=Ztr.mean(0); zstd=np.where(Ztr.std(0)<1e-12,1,Ztr.std(0)); Ztrs=(Ztr-zmean)/zstd
        gp_out=[]
        for j,t in enumerate(target_names):
            gp=fit_gp(Xtr,Ztrs[:,j],rng,cfg['gp']['hyperparameter_candidates_per_fold']); pm,ps=predict_gp(gp,Xtr,Xte); gp_out.append((pm*zstd[j]+zmean[j],ps*zstd[j])); inv=1/gp['ell']; imp_acc[t]+=inv/inv.sum()
        rf_out=[]
        for j,t in enumerate(target_names):
            rf=fit_forest(Xtr,Ztrs[:,j:j+1],cfg['random_seed']+fold*100+j,cfg['random_forest'],cfg['random_forest']['trees_per_fold']); rpm,rps=predict_forest(rf,Xte,True); rf_imp[t]+=rf['importance']; rf_out.append((rpm[:,0],rps[:,0]))
        nd=nearest_distance(Xtr,Xte)
        for local,idx in enumerate(te):
            for j,t in enumerate(target_names):
                spec=cfg['targets'][t]; gm,gs=gp_out[j][0][local],gp_out[j][1][local]; lo,hi=gm-1.96*gs,gm+1.96*gs
                rp,rs=rf_out[j][0][local],rf_out[j][1][local]
                pred_rows.append({'sample_id':ids[idx],'fold':fold,'target':t,'actual':Yraw[idx,j],'gp_pred':float(inverse_y(np.array([gm]),spec)[0]),'gp_lo95':float(inverse_y(np.array([lo]),spec)[0]),'gp_hi95':float(inverse_y(np.array([hi]),spec)[0]),'gp_std_transformed':gs,'rf_pred':float(inverse_y(np.array([rp*zstd[j]+zmean[j]]),spec)[0]),'rf_tree_std_transformed':rs*zstd[j],'nearest_train_distance':nd[local]})
        print(f'completed fold {fold}/{len(split)}',flush=True)
    write_csv(RES/'cross_validated_predictions.csv',pred_rows)
    metric_rows=[]
    for t in target_names:
        rows=[r for r in pred_rows if r['target']==t]; y=np.array([r['actual'] for r in rows]);
        for model,key in [('Gaussian_process','gp_pred'),('Random_forest','rf_pred')]:
            p=np.array([r[key] for r in rows]); m=metrics(y,p); z=transform_y(y,cfg['targets'][t]); zp=transform_y(p,cfg['targets'][t]); mt=metrics(z,zp)
            coverage=float(np.mean([(r['actual']>=r['gp_lo95'] and r['actual']<=r['gp_hi95']) for r in rows])) if model=='Gaussian_process' else ''
            metric_rows.append({'target':t,'model':model,**m,'r2_transformed':mt['r2'],'rmse_transformed':mt['rmse'],'coverage_95':coverage})
    write_csv(RES/'cross_validation_metrics.csv',metric_rows)

    importance=[]
    for t in target_names:
        vals=imp_acc[t]/len(split)
        for f,v in zip(cfg['inputs'],vals): importance.append({'target':t,'model':'GP_inverse_lengthscale','feature':f,'importance':float(v)})
    for t in target_names:
        rfvals=rf_imp[t]/len(split)
        for f,v in zip(cfg['inputs'],rfvals): importance.append({'target':t,'model':'RF_impurity','feature':f,'importance':float(v)})
    write_csv(RES/'feature_importance.csv',importance)

    # Final models use all 256 simulations.
    Xmean=Xraw.mean(0); Xstd=np.where(Xraw.std(0)<1e-12,1,Xraw.std(0)); X=(Xraw-Xmean)/Xstd; Z=np.column_stack([transform_y(Yraw[:,j],cfg['targets'][t]) for j,t in enumerate(target_names)]); Zmean=Z.mean(0); Zstd=np.where(Z.std(0)<1e-12,1,Z.std(0)); Zs=(Z-Zmean)/Zstd
    final_meta={'inputs':cfg['inputs'],'targets':target_names,'log10_inputs':cfg['log10_inputs'],'x_mean':Xmean.tolist(),'x_std':Xstd.tolist(),'z_mean':Zmean.tolist(),'z_std':Zstd.tolist(),'target_transforms':cfg['targets']}
    (MODELS/'preprocessing.json').write_text(json.dumps(final_meta,ensure_ascii=False,indent=2),encoding='utf-8')
    final_gp={}
    for j,t in enumerate(target_names):
        gp=fit_gp(X,Zs[:,j],rng,cfg['gp']['final_candidates']); np.savez_compressed(MODELS/f'gp_{t}.npz',X_train=X,ell=gp['ell'],signal=gp['signal'],noise=gp['noise'],alpha=gp['alpha'],L=gp['L']); final_gp[t]={'signal':gp['signal'],'noise':gp['noise'],'nll':gp['nll'],'lengthscales':gp['ell'].tolist()}
    (MODELS/'gp_hyperparameters.json').write_text(json.dumps(final_gp,ensure_ascii=False,indent=2),encoding='utf-8')
    for j,t in enumerate(target_names):
        final_rf=fit_forest(X,Zs[:,j:j+1],cfg['random_seed']+999+j,cfg['random_forest'],cfg['random_forest']['final_trees'])
        with gzip.open(MODELS/f'random_forest_{t}.json.gz','wt',encoding='utf-8') as f: json.dump({'trees':final_rf['trees'],'importance':final_rf['importance'].tolist()},f,separators=(',',':'))
    parity_plot(FIG/'Fig_01_cross_validated_parity.png',pred_rows,cfg['targets']); importance_plot(FIG/'Fig_02_feature_importance.png',importance,cfg['inputs'],target_names)
    summary={'trained_utc':datetime.now(timezone.utc).isoformat(),'samples':len(Xraw),'inputs':len(cfg['inputs']),'targets':len(target_names),'folds':len(split),'gp_models':len(target_names),'rf_models':len(target_names),'rf_trees_per_final_model':cfg['random_forest']['final_trees'],'runtime_seconds':time.time()-started}
    (RES/'training_log.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
