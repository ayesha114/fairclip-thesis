#!/usr/bin/env bash
# Metric tests, then encode every image and text once per backbone. Safe to restart.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"; ulimit -n 65535 2>/dev/null
step python verify.py || exit 1
for bb in $BACKBONES; do step python cache.py --backbone "$bb"; done
exit $((${FAILED:-0} > 0))
