"""E1 replay: score one E1 seed's checkpoints on the SAME deterministic inputs as
~/AL-ML/reanalysis/deterministic_replay (noise seeds sha256(subject:slice:20261101), no augmentation).
Copied from that replay.py; only RUN/OUT and the arm list changed. Usage: e1_replay.py <seed>"""
import os, sys, json, hashlib, csv, time
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from skimage.metrics import structural_similarity

SEED=int(sys.argv[1])
OUT=(Path(__file__).resolve().parent.parent / 'evidence' / 'e1')/f'seed{SEED}'
OUT.mkdir(parents=True,exist_ok=True)
REPO=Path(os.environ.get('PL_CODE_DIR', Path(__file__).resolve().parent.parent))
RUN=REPO/f'results/e1/seed{SEED}'
DATA=Path(os.environ['BRATS_DIR'])
sys.path.insert(0,str(REPO/'pp_mae'))
from option_baselines import UformerLite
from segmentor import UNetSegmentor
torch.set_num_threads(4)
torch.manual_seed(20261101)
np.random.seed(20261101)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def norm(v):
 m=v>0
 if not m.any():return v
 v=(v-v[m].mean())/(v[m].std()+1e-8)
 return ((v-v.min())/(v.max()-v.min()+1e-8)).clip(0,1)
def crop(v):
 h,w=v.shape[-2:];return v[...,max((h-96)//2,0):max((h-96)//2,0)+96,max((w-96)//2,0):max((w-96)//2,0)+96]
def masks(s):return {'wt':s>0,'tc':(s==1)|(s==3),'et':s==3}

subjects=sorted(pd.read_csv(RUN/'per_slice_metrics.csv').subject.unique())
manifest=[];xs=[];ys=[];gs=[]
for subject in subjects:
 seg=nib.load(str(DATA/subject/(subject+'_seg.nii.gz'))).get_fdata(dtype=np.float32).astype('int64')
 vols=[norm(nib.load(str(DATA/subject/(subject+'_'+mod+'.nii.gz'))).get_fdata(dtype=np.float32)) for mod in ['t1','t1ce','t2','flair']]
 kept=0
 for z in range(seg.shape[2]):
  full=seg[:,:,z]
  if full.sum()<.005*full.size:continue
  gt=np.clip(crop(full),0,3).astype(np.int64)
  clean=np.stack([crop(v[:,:,z]) for v in vols]).astype(np.float32)
  # Independent reproducible stream per patient and source axial index.
  seed=int.from_bytes(hashlib.sha256((subject+':'+str(z)+':20261101').encode()).digest()[:8],'little')
  rng=np.random.default_rng(seed)
  nr=rng.standard_normal(clean.shape).astype(np.float32)*.08
  ni=rng.standard_normal(clean.shape).astype(np.float32)*.08
  noisy=np.sqrt((clean+nr)**2+ni**2).clip(0,1).astype(np.float32)
  manifest.append({'subject':subject,'slice_idx':z,'noise_seed':seed})
  xs.append(noisy);ys.append(clean);gs.append(gt);kept+=1
 print('loaded',subject,kept,flush=True)
X=np.stack(xs);Y=np.stack(ys);G=np.stack(gs)
assert len(X)==1206,(len(X),'unexpected retained count')
del xs,ys,gs
pd.DataFrame(manifest).to_csv(OUT/'slice_manifest.csv',index=False)
specs={'Noisy':None,'Clean':None,'L1':'Uformer-L1.pt','MatchedBase':'Uformer-Base.pt','PathologyLoss':'UformerplusPLcur.pt'}
config={'evaluation_date':time.strftime('%Y-%m-%d'),'description':f'E1 seed {SEED}: deterministic replay of saved models, no retraining','run_dir':str(RUN),'dataset_dir':str(DATA),'subjects':subjects,'n_slices':len(X),'spatial_shape':[96,96],'noise_sigma':.08,'noise_seed_policy':'sha256(subject:slice_idx:20261101), first8 bytes little endian','augmentation':'none; no flips or intensity jitter','normalization':'same volume zscore then minmax as source loader','preselection':'full axial segmentation label sum >= .005*slice pixel count','label_mapping':'clip original labels0..4 to0..3','scope':'only retained96x96 centre crops, not complete patient volumes','device':'cpu','threads':4,'torch':torch.__version__,'numpy':np.__version__,'checkpoint_sha256':{k:sha(RUN/'checkpoints'/v) for k,v in specs.items() if v},'segmentor_sha256':sha(RUN/'checkpoints/segmentor.pt'),'source_sha256':{str(p):sha(p) for p in [REPO/'pp_mae/option_baselines.py',REPO/'pp_mae/segmentor.py',REPO/'pp_mae/brats_loader.py',REPO/'pp_mae/comparison_losses.py',REPO/'pp_mae/losses.py']},'script_sha256':sha(__file__)}
(OUT/'config.json').write_text(json.dumps(config,indent=2))
s=torch.load(RUN/'checkpoints/segmentor.pt',map_location='cpu',weights_only=False)
segmentor=UNetSegmentor(in_channels=4,n_classes=4,base_ch=32).eval();segmentor.load_state_dict(s['model'])
rows=[]
for method,ck in specs.items():
 start=time.time();preds=[]
 if ck:
  c=torch.load(RUN/'checkpoints'/ck,map_location='cpu',weights_only=False)
  model=UformerLite(**c['config']).eval();model.load_state_dict(c['model'])
 savedp=[];saveds=[]
 with torch.inference_mode():
  for b in range(0,len(X),8):
   xx=torch.from_numpy(X[b:b+8]);target=Y[b:b+8]
   pred=model(xx).numpy() if ck else (Y[b:b+8] if method=='Clean' else X[b:b+8])
   sp=segmentor(torch.from_numpy(pred)).argmax(1).numpy()
   for j in range(len(pred)):
    i=b+j;p=pred[j];t=target[j];gt=G[i];pr=sp[j]
    err=(p-t)**2;mse=float(err.mean());den=float((t*t).mean())
    r={'method':method,'subject':manifest[i]['subject'],'slice_idx':manifest[i]['slice_idx'],'psnr':float('inf') if mse==0 else -10*np.log10(mse),'ssim':float(np.mean([structural_similarity(t[k],p[k],data_range=1.0) for k in range(4)])),'nrmse':float(np.sqrt(mse/den)) if den else float('nan')}
    gm=masks(gt);pm=masks(pr)
    for reg in gm:
     g=gm[reg];q=pm[reg];tp=int((g&q).sum());fp=int((~g&q).sum());fn=int((g&~q).sum());n=int(g.sum());npr=int(q.sum());d=n+npr
     r.update({f'gt_{reg}':n,f'pred_{reg}':npr,f'tp_{reg}':tp,f'fp_{reg}':fp,f'fn_{reg}':fn,f'dice_{reg}':2*tp/d if d else float('nan')})
     rmse=float(err[:,g].mean()) if n else float('nan')
     r[f'psnr_{reg}']=float('nan') if not n else (float('inf') if rmse==0 else -10*np.log10(rmse))
    rows.append(r)
    if i<96:savedp.append(p);saveds.append(pr)
 np.savez_compressed(OUT/(method+'.npz'),method=np.array([method]),subject=np.array([m['subject'] for m in manifest[:96]]),slice_idx=np.array([m['slice_idx'] for m in manifest[:96]]),clean=Y[:96],noisy=X[:96],seg_gt=G[:96].astype(np.int8),denoised=np.stack(savedp),seg_pred=np.stack(saveds).astype(np.int8))
 pd.DataFrame(rows).to_csv(OUT/'per_slice_metrics.partial.csv',index=False)
 print('completed',method,'seconds',round(time.time()-start,1),flush=True)
pd.DataFrame(rows).to_csv(OUT/'per_slice_metrics.csv',index=False)
(OUT/'COMPLETE').write_text('All five conditions evaluated on identical deterministic inputs.\n')
print('COMPLETE',flush=True)
