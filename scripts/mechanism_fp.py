"""Where does PathologyLoss's false enhancing tumour come from?  Inference only, CPU, E1 checkpoints.

Setting: exactly the E1 replay input (sigma 0.08, keyed draw 0; identity-checked against
evidence/e1/seed*/per_slice_metrics.csv), 1206 retained crops of the 20 test patients, frozen segmentor.
Arms: Clean (reference image itself), Noisy, L1, MatchedBase, PathologyLoss; E1 seeds 1-3.

Per crop and arm it records
  * predicted-ET pixels split by the reference label underneath (BG, NCR, ED, ET);
  * how many of an arm's false-ET pixels the segmentor ALSO marks as ET on the clean reference image
    (shared_with_clean): false ET that faithful restoration would reproduce, not invent;
  * mean segmentor ET probability on reference NCR and ED pixels (how "ET-like" non-ET tumour looks);
  * T1ce restored-minus-reference mean (signed bias) and mean |error| in BG-brain, ED, NCR and ET.
Output: evidence/mechanism/mechanism_per_slice.csv.gz
"""
import os
import hashlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib, torch

REPO = Path(os.environ.get('PL_CODE_DIR', Path(__file__).resolve().parent.parent)); DATA = Path(os.environ['BRATS_DIR'])
EV = (Path(__file__).resolve().parent.parent / 'evidence')
OUT = EV / 'mechanism'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / 'pp_mae'))
from option_baselines import UformerLite
from segmentor import UNetSegmentor
torch.set_num_threads(4); torch.manual_seed(20261101)
SEEDS, SIGMA = [1, 2, 3], 0.08
ARMS = {'Clean': 'clean', 'Noisy': None, 'L1': 'Uformer-L1.pt', 'MatchedBase': 'Uformer-Base.pt',
        'PathologyLoss': 'UformerplusPLcur.pt'}

def norm(v):                                   # identical to e3_hd95.py / e1_replay.py
    m = v > 0
    if not m.any(): return v
    v = (v - v[m].mean()) / (v[m].std() + 1e-8)
    return ((v - v.min()) / (v.max() - v.min() + 1e-8)).clip(0, 1)
def crop(v):
    h, w = v.shape[-2:]; a, b = max((h - 96) // 2, 0), max((w - 96) // 2, 0)
    return v[..., a:a + 96, b:b + 96]

subjects = sorted(pd.read_csv(EV / 'e1/seed1/per_slice_metrics.csv').subject.unique())
meta, Y, G = [], [], []
for s in subjects:
    seg = nib.load(str(DATA / s / f'{s}_seg.nii.gz')).get_fdata(dtype=np.float32).astype('int64')
    vols = [norm(nib.load(str(DATA / s / f'{s}_{m}.nii.gz')).get_fdata(dtype=np.float32)) for m in ['t1', 't1ce', 't2', 'flair']]
    for z in range(seg.shape[2]):
        full = seg[:, :, z]
        if full.sum() < .005 * full.size: continue
        meta.append((s, z)); G.append(np.clip(crop(full), 0, 3).astype(np.int64))
        Y.append(np.stack([crop(v[:, :, z]) for v in vols]).astype(np.float32))
Y = np.stack(Y); G = np.stack(G); assert len(Y) == 1206, len(Y)
BRAIN = Y[:, 1] > 0                                     # T1ce foreground (background outside the head excluded)

X = np.empty_like(Y)
for i, (s, z) in enumerate(meta):                       # sigma 0.08, draw 0 == E1 replay input
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{s}:{z}:{20261101}'.encode()).digest()[:8], 'little'))
    nr = rng.standard_normal(Y.shape[1:]).astype(np.float32); ni = rng.standard_normal(Y.shape[1:]).astype(np.float32)
    X[i] = np.sqrt((Y[i] + nr * np.float32(SIGMA)) ** 2 + (ni * np.float32(SIGMA)) ** 2).clip(0, 1)

seg_ck = torch.load(REPO / 'results/e1/seed1/checkpoints/segmentor.pt', map_location='cpu', weights_only=False)
SEG = UNetSegmentor(in_channels=4, n_classes=4, base_ch=32).eval(); SEG.load_state_dict(seg_ck['model'])

def restore_and_segment(model, inp):
    P, L, PET = [], [], []
    with torch.inference_mode():
        for b in range(0, len(inp), 8):
            x = torch.from_numpy(inp[b:b + 8])
            p = model(x) if model is not None else x
            logits = SEG(p)
            P.append(p.numpy()); L.append(logits.argmax(1).numpy()); PET.append(torch.softmax(logits, 1)[:, 3].numpy())
    return np.concatenate(P), np.concatenate(L), np.concatenate(PET)

t0 = time.time()
_, CLEAN_LAB, _ = restore_and_segment(None, Y)
CLEAN_ET = CLEAN_LAB == 3
from scipy.ndimage import binary_dilation
CLEAN_ET_DIL = np.stack([binary_dilation(c, iterations=2) for c in CLEAN_ET])
rows = []
for seed in SEEDS:
    for arm, ck in ARMS.items():
        if arm == 'Clean' and seed > 1:                 # clean is seed-independent: copy seed-1 rows
            rows += [dict(r, seed=seed) for r in rows if r['seed'] == 1 and r['method'] == 'Clean']; continue
        if ck == 'clean': model, inp = None, Y
        elif ck is None:  model, inp = None, X
        else:
            c = torch.load(REPO / f'results/e1/seed{seed}/checkpoints/{ck}', map_location='cpu', weights_only=False)
            model = UformerLite(**c['config']).eval(); model.load_state_dict(c['model']); inp = X
        P, LAB, PET = restore_and_segment(model, inp)
        for i, (s, z) in enumerate(meta):
            g, et = G[i], LAB[i] == 3
            r = {'seed': seed, 'method': arm, 'subject': s, 'slice_idx': z,
                 'gt_et_px': int((g == 3).sum()), 'pred_et': int(et.sum())}
            for name, lab in (('bg', 0), ('ncr', 1), ('ed', 2), ('et', 3)):
                r[f'et_on_{name}'] = int((et & (g == lab)).sum())
            fp = et & (g != 3)
            r['fp_et'] = int(fp.sum()); r['tp_et'] = int((et & (g == 3)).sum())
            r['fp_shared_with_clean'] = int((fp & CLEAN_ET[i]).sum())
            novel = fp & ~CLEAN_ET[i]                               # false ET the clean image does not produce
            r['fp_novel'] = int(novel.sum())
            r['fp_novel_tol2'] = int((fp & ~CLEAN_ET_DIL[i]).sum())  # sensitivity: 2-px tolerance around clean ET
            ce = CLEAN_ET[i]; den = int(et.sum() + ce.sum())
            r['dice_vs_clean_et'] = 2 * int((et & ce).sum()) / den if den else np.nan
            for ch, nm in ((1, 't1ce'), (3, 'flair'), (2, 't2')):   # signed restored-minus-reference at novel false ET
                r[f'{nm}_bias_novelfp'] = float((P[i, ch] - Y[i, ch])[novel].mean()) if novel.any() else np.nan
                r[f'{nm}_sum_bias_novelfp'] = float((P[i, ch] - Y[i, ch])[novel].sum()) if novel.any() else 0.0
            for name, lab in (('ncr', 1), ('ed', 2)):
                m = g == lab
                r[f'pet_mean_{name}'] = float(PET[i][m].mean()) if m.any() else np.nan
            d = P[i, 1] - Y[i, 1]                           # T1ce channel
            for name, m in (('bgbrain', BRAIN[i] & (g == 0)), ('ed', g == 2), ('ncr', g == 1), ('et', g == 3)):
                r[f't1ce_bias_{name}'] = float(d[m].mean()) if m.any() else np.nan
                r[f't1ce_mae_{name}'] = float(np.abs(d[m]).mean()) if m.any() else np.nan
            rows.append(r)
        print(f'seed {seed} {arm} done {time.time() - t0:.0f}s', flush=True)

D = pd.DataFrame(rows)
# identity check: predicted-ET counts must equal the E1 replay for every restored arm
for seed in SEEDS:
    ref = pd.read_csv(EV / f'e1/seed{seed}/per_slice_metrics.csv')
    for arm in ['Noisy', 'L1', 'MatchedBase', 'PathologyLoss', 'Clean']:
        A = D[(D.seed == seed) & (D.method == arm)].set_index(['subject', 'slice_idx']).sort_index()
        B = ref[ref.method == arm].set_index(['subject', 'slice_idx']).loc[A.index]
        for col_a, col_b in (('pred_et', 'pred_et'), ('fp_et', 'fp_et'), ('tp_et', 'tp_et')):
            if not np.array_equal(A[col_a].values, B[col_b].values.astype(int)):
                sys.exit(f'IDENTITY CHECK FAILED seed {seed} {arm} {col_a}')
print('IDENTITY CHECK PASSED: predicted, false-positive and true-positive ET equal the E1 replay for all arms and seeds')
D.to_csv(OUT / 'mechanism_per_slice.csv.gz', index=False)
print('written', OUT / 'mechanism_per_slice.csv.gz', len(D), 'rows')
