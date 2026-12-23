#!/usr/bin/env bash
# FairCLIP-F (selected setting: lambda_F 0.5, lambda_K 8, lambda_T 1), all attributes and seeds, then evaluation.
# SELECT=1 repeats the selection on held-out training data (ViT-B/32) and uses its result instead.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"
F=0.5; K=8; T=1
if [ "${SELECT:-0}" = 1 ]; then
  step python select_hparams.py || exit 1
  read -r F K T < <(python -c "import json,os;b=json.load(open(os.environ['RESULTS_DIR']+'/best.json'));print(b['fair'],b['keep'],b['task'])")
fi
for bb in $BACKBONES; do
  for at in gender age race; do for sd in $SEEDS; do
    step python train.py --backbone "$bb" --attr $at --seed $sd --fair $F --keep $K --task $T
  done; done
  step python evaluate.py --backbone "$bb"; step python eval_balanced.py --backbone "$bb"
done
step python report.py
exit $((${FAILED:-0} > 0))
