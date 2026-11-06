# PathologyLoss

Code and summary results for the paper **"Does a Tumour-Weighted Training Loss Help Denoised Brain MRI Keep the Enhancing Tumour? A Controlled Test of PathologyLoss"**.

PathologyLoss adds a nested whole-tumour, tumour-core and enhancing-tumour (ET) L1 penalty to a denoising objective. This repository tests it against a matched control without that penalty (MatchedBase) and against plain L1, using one frozen U-Net segmentor to measure downstream usefulness.

## Main result

PathologyLoss restored the enhancing tumour more accurately but did not reliably improve its segmentation. Compared with MatchedBase, averaged over three training seeds at noise level σ = 0.08:

| Measure | PathologyLoss − MatchedBase |
|---|---|
| ET PSNR | +0.22 dB (better in 18 of 19 patients with ET) |
| Whole-image PSNR | −0.49 dB (better in 0 of 20 patients) |
| ET Dice, 20 patients | −0.014, 90% CI −0.047 to +0.007; equivalence within ±0.02 not established |
| ET Dice, 19 patients with ET | +0.003, 90% CI −0.003 to +0.009 (sensitivity analysis) |
| ET recall (exploratory) | +0.029, 95% CI 0.019 to 0.039 |
| ET precision (exploratory) | −0.024, 95% CI −0.036 to −0.014 |

These results are limited to selected 96 × 96 crops, one segmentor and simulated noise, and the 20 test patients are a reused holdout. See the paper for the full limitations.

## Repository layout

| Path | Contents |
|---|---|
| `pp_mae/losses.py`, `pp_mae/comparison_losses.py` | PathologyLoss and comparison losses |
| `pp_mae/option_baselines.py`, `pp_mae/segmentor.py` | UformerLite denoiser and U-Net segmentor |
| `pp_mae/brats_loader.py`, `pp_mae/evaluation.py` | Data loading and evaluation |
| `run_full_experiment.py` | Training and evaluation entry point |
| `scripts/run_training.sh` | The three-seed training commands |
| `scripts/e1_*.py` | Fixed-input evaluation and three-seed statistics (E1) |
| `scripts/e3_*.py` | Noise-level evaluation, HD95 and statistics (E3) |
| `scripts/mechanism_*.py` | Exploratory precision, recall and false-ET analyses |
| `evidence/` | Summary statistics, test-crop manifests and run configurations |
| `docs/DATA.md` | How to obtain the data, and what is not included |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the analysis

You need BraTS 2021 (see `docs/DATA.md`) and a segmentor checkpoint.

```bash
export BRATS_DIR=/path/to/BraTS2021_data
export SEG_CKPT=/path/to/segmentor.pt

./scripts/run_training.sh                 # writes checkpoints to results/e1/seed{1,2,3}/
cp "$SEG_CKPT" results/e1/seed1/checkpoints/segmentor.pt   # if not already there

for s in 1 2 3; do python3 scripts/e1_replay.py $s; done
python3 scripts/e1_stats.py 1 2 3
python3 scripts/e3_hd95.py
python3 scripts/e3_stats.py
python3 scripts/mechanism_fp.py
python3 scripts/mechanism_stats.py
python3 scripts/mechanism_oppoint.py
```

The training command defaults to Apple MPS. Set `DEVICE` to use another device.

## Reproducibility notes

- The evaluation uses the patients and slices in `evidence/e1/seed*/slice_manifest.csv`. Each crop's noise seed comes from a SHA-256 hash of the patient, slice and a fixed key.
- `evidence/e1/seed*/config.json` records checkpoint and source file SHA-256 hashes. The five source files it lists are byte-identical in this repository. Local folder paths were removed from these configuration files.
- The scripts in `scripts/` differ from the versions that produced the results only in how they find folders. They were not run again after that change.
- The original training run recorded a commit with uncommitted changes, and checkpoints do not store loss settings. The paper discusses this limitation.
- Numerical results can differ across hardware and library versions. The original evaluation recorded torch 2.8.0 and numpy 2.0.2.

## Citation

See `CITATION.cff`.

## License

Code is released under the MIT License. BraTS 2021 data are not included and remain subject to their own terms.
