#!/usr/bin/env bash
# lambda_F = 0: the FairCLIP-F setting without all five fairness terms.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"
for bb in $BACKBONES; do
  for at in gender age race; do for sd in $SEEDS; do
    step python train.py --backbone "$bb" --attr $at --seed $sd --fair 0 --keep 8 --task 1 --tag no-fair
  done; done
  step python evaluate.py --backbone "$bb"
done
python "$FAIRCLIP_ROOT/tools/compare.py" --results "$RESULTS_DIR" --methods clip posthoc no-fair fairclip
exit $((${FAILED:-0} > 0))
