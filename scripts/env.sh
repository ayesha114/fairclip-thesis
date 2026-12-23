# Paths used by every script. Edit the dataset folders, then:  source scripts/env.sh
# A variable that is already set in your shell is kept.
export FAIRCLIP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FAIRCLIP_DIR="$FAIRCLIP_ROOT/fairclip"
export DATA_ROOT="${DATA_ROOT:-$FAIRCLIP_ROOT/data}"
export FAIRFACE_DIR="${FAIRFACE_DIR:-$DATA_ROOT/fairface}"
export FLICKR_DIR="${FLICKR_DIR:-$DATA_ROOT/flickr}"
export COCO_DIR="${COCO_DIR:-$DATA_ROOT/coco}"
export IMNV2_DIR="${IMNV2_DIR:-$DATA_ROOT/imagenetv2}"
export UTK_DIR="${UTK_DIR:-$DATA_ROOT/utkface}"          # optional
export FACET_DIR="${FACET_DIR:-$DATA_ROOT/facet}"        # optional
export CACHE_DIR="${CACHE_DIR:-$FAIRCLIP_ROOT/outputs/cache}"
export CKPT_DIR="${CKPT_DIR:-$FAIRCLIP_ROOT/outputs/ckpt}"
export RESULTS_DIR="${RESULTS_DIR:-$FAIRCLIP_ROOT/outputs/results}"
export BACKBONES="${BACKBONES:-ViT-B/32 ViT-B/16 ViT-L/14 ViT-H/14}"
export SEEDS="${SEEDS:-42 123 456}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$CACHE_DIR" "$CKPT_DIR" "$RESULTS_DIR"
step() { echo "=== $(date '+%H:%M') $*"; "$@" || { echo "!!! FAILED: $*"; FAILED=$((${FAILED:-0} + 1)); return 1; }; }
