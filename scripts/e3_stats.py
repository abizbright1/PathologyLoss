"""E3 + HD95 statistics from evidence/e3/e3_per_slice.csv.gz (or the .partial file with --partial).

Per sigma: patient-level values per (seed, draw), averaged over seeds and draws within patient, then paired
PL-MB and PL-L1 differences over patients (bootstrap rng 7, 10,000 resamples; exact Wilcoxon, zeros dropped).
Dice: Rule D1 (pooled voxels within patient; 1 if truth and prediction both empty), all 20 patients primary;
19 ET-positive patients as sensitivity. TOST PL-MB Dice ET with margin +-0.02 (90% CI inside and both
one-sided Wilcoxon p < .05). HD95: patient mean over crops with truth and prediction both non-empty (mm);
one-sided-empty crops counted separately. Lower HD95 is better.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
f = ROOT / ('evidence/e3/e3_per_slice.partial.csv.gz' if '--partial' in sys.argv else 'evidence/e3/e3_per_slice.csv.gz')
D = pd.read_csv(f)
rng = np.random.default_rng(7)
def boot(d, lo=2.5, hi=97.5):
    d = np.asarray(d); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return [round(float(np.percentile(m, lo)), 4), round(float(np.percentile(m, hi)), 4)]
def wt(d, alt='two-sided'):
    d = np.asarray(d); d = d[d != 0]
    return float(wilcoxon(d, method='exact', alternative=alt).pvalue) if len(d) else 1.0

def patient(B):
    g = B.groupby('subject')
    out = pd.DataFrame(index=sorted(B.subject.unique()))
    for reg in ('et', 'tc', 'wt'):
        s = g[[f'tp_{reg}', f'gt_{reg}', f'pred_{reg}']].sum(); den = s[f'gt_{reg}'] + s[f'pred_{reg}']
        out[f'dice_{reg}'] = np.where(den > 0, 2 * s[f'tp_{reg}'] / den.replace(0, np.nan), 1.0)
        out[f'hd95_{reg}'] = g[f'hd95_{reg}'].mean()
        out[f'onesided_{reg}'] = g[f'hd_onesided_{reg}'].sum()
    out['psnr'] = g.psnr.mean(); out['psnr_et'] = g.psnr_et.mean()
    out['fp_et_crops'] = g.apply(lambda x: int(((x.gt_et == 0) & (x.pred_et > 0)).sum()), include_groups=False)
    return out

res = {'source': f.name, 'sigmas': {}}
for sigma, S in D.groupby('sigma'):
    seeds, draws = sorted(S.seed.unique()), sorted(S.draw.unique())
    arms = {}
    for arm in ('L1', 'MatchedBase', 'PathologyLoss', 'Noisy'):
        A = S[S.method == arm]
        frames = [patient(A[(A.seed == s) & (A.draw == k)]) for s in (seeds if arm != 'Noisy' else [1]) for k in draws
                  if len(A[(A.seed == s) & (A.draw == k)])]
        arms[arm] = sum(frames) / len(frames)          # average over seeds and draws within patient
    pos = S[(S.method == 'L1')].groupby('subject').gt_et.sum() > 0
    R = {'n_seeds': len(seeds), 'n_draws': len(draws),
         'means': {a: {k: round(float(v), 4) for k, v in arms[a][['dice_et', 'dice_tc', 'dice_wt', 'hd95_et', 'hd95_tc', 'hd95_wt', 'psnr', 'psnr_et', 'fp_et_crops', 'onesided_et']].mean().items()} for a in arms},
         'contrasts': {}}
    for comp in ('MatchedBase', 'L1'):
        for col in ('dice_et', 'dice_tc', 'dice_wt', 'hd95_et', 'hd95_tc', 'hd95_wt', 'psnr', 'psnr_et'):
            d = (arms['PathologyLoss'][col] - arms[comp][col]).dropna()
            better = (d < 0) if col.startswith('hd95') else (d > 0)
            R['contrasts'][f'PL-{comp} {col}'] = {'mean': round(float(d.mean()), 4), 'ci95': boot(d), 'p': round(wt(d), 4),
                                                   'pl_better': f'{int(better.sum())}/{len(d)}'}
    d = (arms['PathologyLoss'].dice_et - arms['MatchedBase'].dice_et)
    ci = boot(d, 5, 95); pl, pu = wt(d + .02, 'greater'), wt(d - .02, 'less')
    R['TOST PL-MB dice_et (20)'] = {'ci90': ci, 'equivalent': bool(-.02 < ci[0] and ci[1] < .02 and max(pl, pu) < .05)}
    ds = d[pos]; ci = boot(ds, 5, 95)
    R['sensitivity 19 ET-positive PL-MB dice_et'] = {'mean': round(float(ds.mean()), 4), 'ci90': ci,
                                                     'within_margin': bool(-.02 < ci[0] and ci[1] < .02)}
    res['sigmas'][str(sigma)] = R

out = ROOT / 'evidence/e3' / ('e3_stats.partial.json' if '--partial' in sys.argv else 'e3_stats.json')
out.write_text(json.dumps(res, indent=1))
for sg, R in res['sigmas'].items():
    print(f"\n=== sigma {sg}  ({R['n_seeds']} seeds x {R['n_draws']} draws) ===")
    print(f"{'arm':<14}{'DiceET':>8}{'HD95ET':>8}{'HD95TC':>8}{'HD95WT':>8}{'PSNR':>8}{'PSNR_ET':>8}{'falseET':>8}")
    for a, m in R['means'].items():
        print(f"{a:<14}{m['dice_et']:>8.4f}{m['hd95_et']:>8.2f}{m['hd95_tc']:>8.2f}{m['hd95_wt']:>8.2f}{m['psnr']:>8.2f}{m['psnr_et']:>8.2f}{m['fp_et_crops']*20:>8.0f}")
    for k, c in R['contrasts'].items():
        print(f"  {k:<26}{c['mean']:+.4f} {c['ci95']} p={c['p']:.4f} PL better {c['pl_better']}")
    print('  TOST', R['TOST PL-MB dice_et (20)'], '| sens', R['sensitivity 19 ET-positive PL-MB dice_et'])
