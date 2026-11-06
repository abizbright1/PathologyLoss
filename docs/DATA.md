# Data

## BraTS 2021

This study uses BraTS 2021. Obtain the data from the challenge organisers and accept their terms. Expected layout:

```
BraTS2021_data/
  BraTS2021_00002/
    BraTS2021_00002_t1.nii.gz
    BraTS2021_00002_t1ce.nii.gz
    BraTS2021_00002_t2.nii.gz
    BraTS2021_00002_flair.nii.gz
    BraTS2021_00002_seg.nii.gz
```

Set `BRATS_DIR` to this folder.

## Not included

- BraTS images and segmentation labels
- Restored image crops
- Trained model checkpoints, including the segmentor
- Per-slice result tables

## Included

- Summary statistics in `evidence/`
- Test patient IDs, axial slice indices and noise seeds in `evidence/e1/seed*/slice_manifest.csv`
