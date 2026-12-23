#!/usr/bin/env bash
# One component removed at a time (thesis: seed 42 on four backbones; ViT-B/32 also has seeds 123 and 456).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"
for bb in $BACKBONES; do
  for ab in mean cov retr dpg proc task keep adatemp trainproj infproj txtdeb imgdeb; do
    for at in gender age race; do for sd in ${ABL_SEEDS:-42}; do
      step python train.py --backbone "$bb" --attr $at --seed $sd --fair 0.5 --keep 8 --task 1 --no $ab --tag no-$ab
    done; done
  done
  step python evaluate.py --backbone "$bb"
done
exit $((${FAILED:-0} > 0))
