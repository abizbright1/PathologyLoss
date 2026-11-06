"""Why ET Dice stays flat: segmentor operating point per arm (patient-level ET precision/recall from pooled pixels),
E1 replay input (mechanism_per_slice) and all E3 noise levels (e3_per_slice). Output: evidence/mechanism/oppoint_stats.json"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd
EV = (Path(__file__).resolve().parent.parent / 'evidence')
rng = np.random.default_rng(20261105)
def boot(x, n=10000):
    x = x[~np.isnan(x)]; m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
D = pd.read_csv(EV / 'mechanism/mechanism_per_slice.csv.gz')
g = D.groupby(['seed', 'method', 'subject'])[['tp_et', 'fp_et', 'gt_et_px', 'pred_et', 'fp_novel_tol2']].sum().reset_index()
g['prec'] = g.tp_et / g.pred_et.replace(0, np.nan); g['rec'] = g.tp_et / g.gt_et_px.replace(0, np.nan)
M = g.groupby(['method', 'subject'])[['tp_et', 'fp_et', 'gt_et_px', 'pred_et', 'prec', 'rec']].mean()
R = {'pooled': {}, 'contrast': {}}
for m in ['Noisy', 'L1', 'MatchedBase', 'PathologyLoss', 'Clean']:
    t = M.loc[m].sum(); R['pooled'][m] = {'precision': float(t.tp_et / t.pred_et), 'recall': float(t.tp_et / t.gt_et_px), 'dice': float(2 * t.tp_et / (t.pred_et + t.gt_et_px)),
        'tp': float(t.tp_et), 'fp': float(t.fp_et), 'mean_patient_prec': float(M.loc[m].prec.mean()), 'mean_patient_rec': float(M.loc[m].rec.mean())}
for a, b in [('PathologyLoss', 'MatchedBase'), ('PathologyLoss', 'L1'), ('MatchedBase', 'L1')]:
    for q in ['prec', 'rec']:
        d = (M.loc[a][q] - M.loc[b][q]).dropna().values
        R['contrast'][f'{a}-{b}:{q}'] = {'diff': float(d.mean()), 'ci95': boot(d), 'pos': int((d > 0).sum()), 'neg': int((d < 0).sum()), 'n': len(d)}
fpc = (M.loc['PathologyLoss'].fp_et <= M.loc['Clean'].fp_et)
R['pl_fp_le_clean_patients'] = int(fpc.sum())
R['excess'] = {}
tot = D.groupby(['seed','method'])[['fp_et','fp_novel','fp_novel_tol2','fp_shared_with_clean']].sum().groupby('method').mean()
ex = tot.loc['PathologyLoss'] - tot.loc['MatchedBase']
R['excess'] = {k: float(v) for k, v in ex.items()}; R['excess']['share_within_2px_of_clean_ET'] = float(1 - ex.fp_novel_tol2 / ex.fp_et); R['excess']['share_exact_shared'] = float(ex.fp_shared_with_clean / ex.fp_et)
# E3
E = pd.read_csv(EV / 'e3/e3_per_slice.csv.gz')
E['fp_et'] = E.pred_et - E.tp_et
tpc, fpc_, gtc = 'tp_et', 'fp_et', 'gt_et'
if {tpc, fpc_, gtc} <= set(E.columns):
    x = E.groupby(['sigma', 'draw', 'seed', 'method', 'subject'])[[tpc, fpc_, gtc]].sum().reset_index()
    x['prec'] = x[tpc] / (x[tpc] + x[fpc_]).replace(0, np.nan); x['rec'] = x[tpc] / x[gtc].replace(0, np.nan)
    Y = x.groupby(['sigma', 'method', 'subject'])[['prec', 'rec', tpc, fpc_, gtc]].mean()
    R['e3'] = {}
    for s in sorted(E.sigma.unique()):
        for q in ['prec', 'rec']:
            d = (Y.loc[(s, 'PathologyLoss')][q] - Y.loc[(s, 'MatchedBase')][q]).dropna().values
            R['e3'][f'{s}:{q}'] = {'diff': float(d.mean()), 'ci95': boot(d), 'pos': int((d > 0).sum()), 'neg': int((d < 0).sum())}
        for m in ['L1','MatchedBase','PathologyLoss']:
            t = Y.loc[(s, m)].sum(); R['e3'][f'{s}:{m}'] = {'tp': float(t[tpc]), 'fp': float(t[fpc_]), 'prec': float(t[tpc]/(t[tpc]+t[fpc_])), 'rec': float(t[tpc]/t[gtc])}
json.dump(R, open(EV / 'mechanism/oppoint_stats.json', 'w'), indent=1); print('ok')
