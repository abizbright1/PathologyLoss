#!/usr/bin/env bash
# Trains L1, MatchedBase and PathologyLoss with seeds 1-3 (patient split 42, per-arm seed reset,
# fixed test noise, no test augmentation) against one frozen segmentor.
# Set BRATS_DIR to your BraTS 2021 folder and SEG_CKPT to the segmentor checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?Set BRATS_DIR}" "${SEG_CKPT:?Set SEG_CKPT}"
for S in ${SEEDS:-1 2 3}; do
  OUT=results/e1/seed$S
  mkdir -p "$OUT"
  python3 run_full_experiment.py "$BRATS_DIR" \
    --models "Noisy,Clean,Uformer-L1,Uformer-Base,Uformer+PLcur" \
    --seed "$S" --split_seed 42 --epochs "${EPOCHS:-50}" --max_subjects "${MAX_SUBJ:-100}" \
    --patch_size 96 --sigma 0.08 --batch_size 4 --device "${DEVICE:-mps}" --dump_slices 96 \
    --seg_ckpt "$SEG_CKPT" --skip_aux --per_arm_seed --eval_seed 2026 --no_eval_aug \
    --out "$OUT" 2>&1 | tee "$OUT/train.log"
done
