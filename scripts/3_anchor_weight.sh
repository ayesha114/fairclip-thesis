#!/usr/bin/env bash
# Sensitivity to the anchor weight lambda_K. KEEPS="128" trains FairCLIP-U only.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"
for bb in $BACKBONES; do
  for k in ${KEEPS:-32 64 128 256 512}; do for at in gender age race; do for sd in $SEEDS; do
    step python train.py --backbone "$bb" --attr $at --seed $sd --fair 0.5 --keep $k --task 1 --tag sens-k$k
  done; done; done
  step python evaluate.py --backbone "$bb"
done
exit $((${FAILED:-0} > 0))
