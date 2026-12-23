#!/usr/bin/env bash
# t-SNE, spectrum and convergence figures, and the linear / non-linear probes (needs step 2, and KEEPS=128 of step 3).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$FAIRCLIP_DIR"
step python viz.py --backbone ViT-B/32
step python "$FAIRCLIP_ROOT/tools/dump_viz.py"
step python "$FAIRCLIP_ROOT/tools/probes.py" "$RESULTS_DIR/viz/tsne_ViT-B_16.npz"
exit $((${FAILED:-0} > 0))
