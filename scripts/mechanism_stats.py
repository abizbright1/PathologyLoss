"""Patient-level statistics for evidence/mechanism/mechanism_per_slice.csv.gz.
Pixels are summed over crops per patient x seed x arm, seeds averaged within patient, then paired arm differences over
the 20 patients: percentile bootstrap (10,000 patient resamples, fixed seed), Wilcoxon check, Holm over the 4 primary
PL-MB quantities (A novel false ET, B false ET shared with the clean-image error, C T1ce bias at novel false ET,
D Dice between the arm's ET map and the clean-image ET map). Also: without patient 00112, and per seed.
Output: evidence/mechanism/mechanism_stats.json
"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
EV = (Path(__file__).resolve().parent.parent / 'evidence' / 'mechanism')
D = pd.read_csv(EV / 'mechanism_per_slice.csv.gz')
clean = D[(D.method == 'Clean') & (D.seed == 1)].set_index(['subject', 'slice_idx']).pred_et.rename('clean_et')
D = D.join(clean, on=['subject', 'slice_idx'])
den = D.pred_et + D.clean_et
D['inter_clean'] = (D.dice_vs_clean_et.fillna(0) * den / 2).round()
D['free'] = D.gt_et_px == 0
cnt = ['pred_et','tp_et','fp_et','fp_novel','fp_novel_tol2','fp_shared_with_clean','et_on_bg','et_on_ncr','et_on_ed','clean_et','inter_clean',
       't1ce_sum_bias_novelfp','flair_sum_bias_novelfp','t2_sum_bias_novelfp']
g = D.groupby(['seed','method','subject'])
P = g[cnt].sum()
P['fp_free'] = D[D.free].groupby(['seed','method','subject']).fp_et.sum().reindex(P.index, fill_value=0)
P['fp_pos'] = P.fp_et - P.fp_free
P['free_crops_with_et'] = D[D.free & (D.pred_et > 0)].groupby(['seed','method','subject']).size().reindex(P.index, fill_value=0)
for c in ['pet_mean_ed','pet_mean_ncr','t1ce_bias_ed','t1ce_bias_ncr','t1ce_bias_et','t1ce_bias_bgbrain','t1ce_mae_ed','t1ce_mae_ncr','t1ce_mae_et','t1ce_mae_bgbrain']:
    P[c] = g[c].mean()
P['dice_clean'] = np.where(P.pred_et + P.clean_et > 0, 2 * P.inter_clean / (P.pred_et + P.clean_et).replace(0, np.nan), 1.0)
P['t1ce_bias_novel'] = P.t1ce_sum_bias_novelfp / P.fp_novel.replace(0, np.nan)
P['flair_bias_novel'] = P.flair_sum_bias_novelfp / P.fp_novel.replace(0, np.nan)
P['share_novel'] = P.fp_novel / P.fp_et.replace(0, np.nan)
M = P.groupby(['method','subject']).mean(numeric_only=True)          # seeds averaged within patient

rng = np.random.default_rng(20261105)
def boot(x, n=10000):
    x = x[~np.isnan(x)]; idx = rng.integers(0, len(x), (n, len(x))); m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def contrast(q, a='PathologyLoss', b='MatchedBase', drop=None, tab=M):
    A, B = tab.loc[a][q], tab.loc[b][q]
    d = (A - B).dropna()
    if drop: d = d.drop(drop, errors='ignore')
    x = d.values; nz = x[x != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
    return {'mean_a': float(A.reindex(d.index).mean()), 'mean_b': float(B.reindex(d.index).mean()), 'diff': float(x.mean()), 'ci95': boot(x),
            'n': int(len(x)), 'n_pos': int((x > 0).sum()), 'n_neg': int((x < 0).sum()), 'wilcoxon_p': p}
PRIMARY = ['fp_novel', 'fp_shared_with_clean', 't1ce_bias_novel', 'dice_clean']
OTHER = ['fp_et','fp_free','fp_pos','free_crops_with_et','fp_novel_tol2','et_on_bg','et_on_ncr','et_on_ed','tp_et','pred_et','pet_mean_ed','pet_mean_ncr',
         't1ce_bias_ed','t1ce_bias_ncr','t1ce_bias_et','t1ce_bias_bgbrain','t1ce_mae_ed','t1ce_mae_ncr','t1ce_mae_et','t1ce_mae_bgbrain','flair_bias_novel']
R = {'pl_mb': {q: contrast(q) for q in PRIMARY + OTHER},
     'pl_l1': {q: contrast(q, b='L1') for q in PRIMARY + OTHER},
     'mb_l1': {q: contrast(q, 'MatchedBase', 'L1') for q in PRIMARY + OTHER},
     'pl_mb_no112': {q: contrast(q, drop='BraTS2021_00112') for q in PRIMARY + OTHER}}
ps = [R['pl_mb'][q]['wilcoxon_p'] for q in PRIMARY]
order = np.argsort(ps); adj = [0]*4; run = 0
for k, i in enumerate(order):
    run = max(run, min(1, ps[i] * (4 - k))); adj[i] = run
for q, a in zip(PRIMARY, adj): R['pl_mb'][q]['holm_p'] = float(a)
R['per_seed_pl_mb'] = {str(s): {q: float((P.loc[s].loc['PathologyLoss'][q] - P.loc[s].loc['MatchedBase'][q]).mean()) for q in ['fp_et','fp_novel','fp_shared_with_clean','dice_clean']} for s in (1,2,3)}
R['totals_per_arm_seedavg_pixels'] = {m: {q: float(M.loc[m][q].sum()) for q in ['pred_et','tp_et','fp_et','fp_novel','fp_shared_with_clean','et_on_bg','et_on_ncr','et_on_ed','fp_free','fp_pos']} for m in ['Clean','Noisy','L1','MatchedBase','PathologyLoss']}
R['arm_means'] = {m: {q: float(M.loc[m][q].mean()) for q in ['dice_clean','t1ce_bias_novel','flair_bias_novel','pet_mean_ed','pet_mean_ncr','t1ce_bias_ed','t1ce_bias_ncr','t1ce_bias_et','t1ce_bias_bgbrain']} for m in ['Noisy','L1','MatchedBase','PathologyLoss']}
R['p112'] = {m: {str(s): {q: float(P.loc[s].loc[m].loc['BraTS2021_00112'][q]) for q in ['pred_et','fp_novel','fp_shared_with_clean','et_on_ncr','et_on_ed','et_on_bg']} for s in (1,2,3)} for m in ['Clean','L1','MatchedBase','PathologyLoss']}
json.dump(R, open(EV / 'mechanism_stats.json', 'w'), indent=1)
def row(q, t='pl_mb'):
    r = R[t][q]; print(f"{q:24s} {r['mean_a']:9.3f} {r['mean_b']:9.3f} {r['diff']:+9.3f} [{r['ci95'][0]:+8.3f},{r['ci95'][1]:+8.3f}] +{r['n_pos']:2d}/-{r['n_neg']:2d} n={r['n']:2d} p={r['wilcoxon_p'] if r['wilcoxon_p'] is None else round(r['wilcoxon_p'],4)} holm={round(r['holm_p'],4) if 'holm_p' in r else ''}")
for t in ('pl_mb','pl_mb_no112','pl_l1','mb_l1'):
    print('\n==',t,' (A, B, A-B, 95% CI; patient means, pixels per patient)')
    for q in PRIMARY + OTHER: row(q,t)
print('\ntotals'); print(pd.DataFrame(R['totals_per_arm_seedavg_pixels']).round(1).to_string())
print('\nper seed'); print(pd.DataFrame(R['per_seed_pl_mb']).round(3).to_string())
print('\n00112'); print(json.dumps(R['p112']['PathologyLoss'])); print(json.dumps(R['p112']['MatchedBase'])); print(json.dumps(R['p112']['Clean']['1']))
