"""E3 (noise levels x noise draws) + HD95 on the E1 checkpoints. Inference only, CPU, no training.

Conditions: E1 seed in {1,2,3} x sigma in {0.04, 0.08, 0.12} x draw k in {0,1,2}; arms Noisy, L1,
MatchedBase, PathologyLoss; the 1206 retained crops of the 20 test patients (same selection as e1_replay.py).
Noise: per (subject, slice, draw) stream keyed sha256(subject:slice:{20261101+k}); the SAME standard-normal
draws are scaled by sigma, so levels are paired. sigma=0.08, k=0 is identical to the E1 replay input
(checked against evidence/e1/seed*/per_slice_metrics.csv before results are written).
HD95: 2-D per crop and region, symmetric 95th percentile of boundary-to-boundary distances in pixels
(BraTS is 1 mm isotropic, so pixels = mm). Only when truth and prediction are both non-empty; crops where
exactly one is empty are counted (hd_onesided_<reg>) and not given a distance.
No SSIM (time). Output: evidence/e3/e3_per_slice.csv.gz and e3_conditions_done.txt.
"""
import os
import hashlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib, torch
from scipy.ndimage import binary_erosion, distance_transform_edt

REPO = Path(os.environ.get('PL_CODE_DIR', Path(__file__).resolve().parent.parent)); DATA = Path(os.environ['BRATS_DIR'])
OUT = (Path(__file__).resolve().parent.parent / 'evidence' / 'e3'); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / 'pp_mae'))
from option_baselines import UformerLite
from segmentor import UNetSegmentor
torch.set_num_threads(4); torch.manual_seed(20261101)
SEEDS, SIGMAS, DRAWS = [1, 2, 3], [0.04, 0.08, 0.12], [0, 1, 2]
ARMS = {'Noisy': None, 'L1': 'Uformer-L1.pt', 'MatchedBase': 'Uformer-Base.pt', 'PathologyLoss': 'UformerplusPLcur.pt'}

def norm(v):
    m = v > 0
    if not m.any(): return v
    v = (v - v[m].mean()) / (v[m].std() + 1e-8)
    return ((v - v.min()) / (v.max() - v.min() + 1e-8)).clip(0, 1)
def crop(v):
    h, w = v.shape[-2:]; a, b = max((h - 96) // 2, 0), max((w - 96) // 2, 0)
    return v[..., a:a + 96, b:b + 96]
def masks(s): return {'wt': s > 0, 'tc': (s == 1) | (s == 3), 'et': s == 3}
def hd95(a, b):
    sa = a & ~binary_erosion(a); sb = b & ~binary_erosion(b)
    da = distance_transform_edt(~sa); db = distance_transform_edt(~sb)
    return float(np.percentile(np.concatenate([db[sa], da[sb]]), 95))

# ---- load the 1206 retained crops once (same rules as e1_replay.py) ----
subjects = sorted(pd.read_csv(Path(__file__).resolve().parent.parent / 'evidence/e1/seed1/per_slice_metrics.csv').subject.unique())
meta, Y, G = [], [], []
for s in subjects:
    seg = nib.load(str(DATA / s / f'{s}_seg.nii.gz')).get_fdata(dtype=np.float32).astype('int64')
    vols = [norm(nib.load(str(DATA / s / f'{s}_{m}.nii.gz')).get_fdata(dtype=np.float32)) for m in ['t1', 't1ce', 't2', 'flair']]
    for z in range(seg.shape[2]):
        full = seg[:, :, z]
        if full.sum() < .005 * full.size: continue
        meta.append((s, z)); G.append(np.clip(crop(full), 0, 3).astype(np.int64))
        Y.append(np.stack([crop(v[:, :, z]) for v in vols]).astype(np.float32))
    print('loaded', s, flush=True)
Y = np.stack(Y); G = np.stack(G); assert len(Y) == 1206, len(Y)
GM = [masks(g) for g in G]

def standard_normals(k):
    nr, ni = np.empty_like(Y), np.empty_like(Y)
    for i, (s, z) in enumerate(meta):
        key = int.from_bytes(hashlib.sha256(f'{s}:{z}:{20261101 + k}'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(key)
        nr[i] = rng.standard_normal(Y.shape[1:]).astype(np.float32)
        ni[i] = rng.standard_normal(Y.shape[1:]).astype(np.float32)
    return nr, ni

seg_ck = torch.load(REPO / 'results/e1/seed1/checkpoints/segmentor.pt', map_location='cpu', weights_only=False)
segmentor = UNetSegmentor(in_channels=4, n_classes=4, base_ch=32).eval(); segmentor.load_state_dict(seg_ck['model'])
models = {}
for seed in SEEDS:
    for arm, ck in ARMS.items():
        if ck:
            c = torch.load(REPO / f'results/e1/seed{seed}/checkpoints/{ck}', map_location='cpu', weights_only=False)
            m = UformerLite(**c['config']).eval(); m.load_state_dict(c['model']); models[(seed, arm)] = m

rows = []; t0 = time.time()
for k in DRAWS:
    NR, NI = standard_normals(k)
    for sigma in SIGMAS:
        X = np.sqrt((Y + NR * np.float32(sigma)) ** 2 + (NI * np.float32(sigma)) ** 2).clip(0, 1).astype(np.float32)
        for seed in SEEDS:
            for arm in ARMS:
                if arm == 'Noisy' and seed != 1: continue          # Noisy does not depend on the seed
                with torch.inference_mode():
                    for b in range(0, len(X), 8):
                        xx = torch.from_numpy(X[b:b + 8])
                        P = models[(seed, arm)](xx).numpy() if arm != 'Noisy' else X[b:b + 8]
                        S = segmentor(torch.from_numpy(P)).argmax(1).numpy()
                        for j in range(len(P)):
                            i = b + j; err = (P[j] - Y[i]) ** 2; mse = float(err.mean())
                            r = {'seed': seed, 'sigma': sigma, 'draw': k, 'method': arm, 'subject': meta[i][0],
                                 'slice_idx': meta[i][1], 'psnr': -10 * np.log10(mse)}
                            pm = masks(S[j])
                            for reg, g in GM[i].items():
                                q = pm[reg]; n = int(g.sum()); npr = int(q.sum())
                                r.update({f'gt_{reg}': n, f'pred_{reg}': npr, f'tp_{reg}': int((g & q).sum())})
                                r[f'psnr_{reg}'] = -10 * np.log10(float(err[:, g].mean())) if n else np.nan
                                r[f'hd95_{reg}'] = hd95(g, q) if n and npr else np.nan
                                r[f'hd_onesided_{reg}'] = int((n > 0) != (npr > 0))
                            rows.append(r)
                print(f'done draw={k} sigma={sigma} seed={seed} {arm}  {time.time() - t0:.0f}s', flush=True)
        if k == 0 and sigma == 0.08:   # identity check against the E1 replay before going further
            D = pd.DataFrame(rows); D = D[(D.sigma == 0.08) & (D.draw == 0)]
            for seed in SEEDS:
                E = pd.read_csv(Path(__file__).resolve().parent.parent / f'evidence/e1/seed{seed}/per_slice_metrics.csv')
                for arm in ['L1', 'MatchedBase', 'PathologyLoss']:
                    a = D[(D.seed == seed) & (D.method == arm)][['tp_et', 'pred_et', 'tp_wt', 'pred_wt']].to_numpy()
                    e = E[E.method == arm][['tp_et', 'pred_et', 'tp_wt', 'pred_wt']].to_numpy()
                    if not np.array_equal(a, e):
                        sys.exit(f'IDENTITY CHECK FAILED seed {seed} {arm}: E3 sigma .08 draw 0 differs from E1 replay')
            print('IDENTITY CHECK PASSED: sigma .08 draw 0 reproduces E1 replay counts exactly', flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'e3_per_slice.partial.csv.gz', index=False)
pd.DataFrame(rows).to_csv(OUT / 'e3_per_slice.csv.gz', index=False)
(OUT / 'COMPLETE').write_text('E3 + HD95 complete\n')
print('COMPLETE', round(time.time() - t0), 's', flush=True)
