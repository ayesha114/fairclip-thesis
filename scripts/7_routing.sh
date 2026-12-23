#!/usr/bin/env bash
# Prompt routing test, Table 6.14 (needs step 2, and KEEPS=128 of step 3, for all four backbones).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"
step python "$FAIRCLIP_ROOT/tools/eval_routing.py" | tee "$RESULTS_DIR/routing.txt"
exit "${PIPESTATUS[0]}"
