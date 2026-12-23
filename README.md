# FairCLIP: Reducing Social Bias in Vision-Language Models

Code and result files of the MS thesis of Ayesha Kalsoom, supervised by Dr. Afia Zafar, FAST-NUCES Islamabad, 2026.

FairCLIP keeps CLIP frozen and trains two small residual adapters on its stored embeddings. The image bias subspace is computed from group centroids by SVD, the text bias subspace comes from attribute prompts, and both are removed during training and at inference.

| Name in the thesis | Name in the result files | Meaning |
|---|---|---|
| Baseline CLIP | `clip` | pretrained CLIP |
| FairCLIP-P | `posthoc` | projection only, no training |
| FairCLIP-F | `fairclip` | selected setting, λF 0.5, λK 8, λT 1 |
| FairCLIP-U | `sens-k128` | same with anchor weight λK 128 |
| λF = 0 | `no-fair` | trained without the five fairness terms |
| Ablation | `no-<component>` | one component removed |

Rows ending in `+noproj` use the same checkpoint without the projection. Rows named `sens-k32A` are an exploratory rescaling of the adapters that is not part of the thesis.

## 1. Quick check, no dataset needed

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/smoke_test.py      # full pipeline on random embeddings, GPU or CPU, one to two minutes
python tests/test_routing.py    # prompt routing rules
(cd fairclip && python verify.py)   # metric code against reference implementations
```

The thesis numbers can be read from the stored result files:

```bash
python tools/compare.py --results results/fairclip --methods clip posthoc fairclip sens-k128
python tools/compare.py --results results/fairclip --methods clip fairclip --dataset utkface
python tools/compare.py --results results/no_fairness_terms --methods posthoc no-fair
```

Expected means over four backbones, three attributes and three seeds (FairFace validation split):

| Metric | CLIP | FairCLIP-P | FairCLIP-F | FairCLIP-U |
|---|---|---|---|---|
| DPG ↓ | 0.0329 | 0.0112 | 0.0040 | 0.0077 |
| MaxSkew ↓ | 0.472 | 0.324 | 0.274 | 0.297 |
| NDKL ↓ | 0.229 | 0.173 | 0.140 | 0.155 |
| ImageNetV2 Top-1 ↑ | 64.6 | 64.4 | 55.6 | 62.4 |
| Flickr30k IR@5 ↑ | 87.7 | 86.7 | 90.3 | 89.4 |

## 2. Datasets

No dataset is included. Download each one from its owner, accept its licence, and place it under `data/` (or set the variables in `scripts/env.sh`).

| Dataset | Expected files | Use |
|---|---|---|
| FairFace | `fairface/labels/{train,val}/{train,val}_labels.csv`, `fairface/imgs/train_val/{train,val}/*.jpg` | training, evaluation |
| Flickr30k | `flickr/data/flickr30k_{train,test}.json`, `flickr/flickr30k-images/*.jpg` | training, retrieval |
| COCO Captions 2017 | `coco/annotations/captions_{train,val}2017.json`, `coco/{train,val}2017/*.jpg` | training, retrieval |
| ImageNetV2 | `imagenetv2/` (fetched by the `imagenetv2_pytorch` package) | zero-shot accuracy |
| UTKFace (optional) | `utkface/**/*.jpg` | out of domain |
| FACET (optional) | `facet/annotations/annotations.csv`, `facet/imgs_{1,2,3}/*.jpg` | out of domain |

The `file` column of the FairFace label files must be a path below `imgs/train_val/`. Each Flickr30k JSON file is a list of `{"image": "flickr30k-images/<name>.jpg", "caption": "..." or ["...", ...]}`. A missing optional dataset is reported and skipped.

## 3. Reproduce the experiments

An NVIDIA GPU is needed. Every script can be stopped and started again; finished work is reused.

| Step | Command | Thesis |
|---|---|---|
| Store the CLIP embeddings | `bash scripts/1_cache.sh` | Chapter 5 |
| FairCLIP-F, all metrics | `bash scripts/2_main.sh` | Sections 6.2 to 6.6, 6.10 |
| FairCLIP-U only | `KEEPS=128 bash scripts/3_anchor_weight.sh` | Section 6.7 |
| All anchor weights | `bash scripts/3_anchor_weight.sh` | Section 6.7 |
| Ablation | `bash scripts/4_ablation.sh` | Section 6.9 |
| Without fairness terms | `bash scripts/5_no_fairness_terms.sh` | Section 6.9.1 |
| Prompt routing test | `bash scripts/7_routing.sh` | Section 6.8 |
| Figures and probes | `bash scripts/6_figures.sh` | Section 6.11 |
| Prompt routing test | `source scripts/env.sh && python tools/eval_routing.py` | Section 6.8 |

For a short run on the smallest backbone:

```bash
BACKBONES="ViT-B/32" SEEDS="42" bash scripts/1_cache.sh
BACKBONES="ViT-B/32" SEEDS="42" bash scripts/2_main.sh
```

The ablation of the thesis uses seed 42 on all backbones and seeds 42, 123 and 456 on ViT-B/32. `ABL_SEEDS="42 123 456" bash scripts/4_ablation.sh` runs all three seeds everywhere.

Prompt routing (`fairclip/routing.py`) uses a list of 48 English gender words.

`SELECT=1 bash scripts/2_main.sh` repeats the choice of the loss weights. The choice uses only a held-out part of the training data; the stored outcome is `results/fairclip/best.json`.

One training run took under one minute on stored embeddings with an RTX 4000 Ada (20 GB) and used at most 3.4 GB of GPU memory. Storing the embeddings takes longer. Small differences from the stored numbers are expected with other hardware or library versions.

## 4. Comparison with Zhang et al. (CVPR 2025)

See `zhang_comparison/README.md`. Their code is not copied here because their repository has no licence file.

## 5. Contents

```
fairclip/           method, training, evaluation, metrics, prompt routing
scripts/            one script per experiment
tools/              comparison tables, embedding export, probes
tests/              smoke test and routing test
results/            result files of the thesis runs
zhang_comparison/   wrappers around the code of Zhang et al.
environment/        full package list of the thesis machine
```

## Notes

- The demographic labels are perceived attributes given by annotators, so the models should not be used to decide the gender, age or race of a real person.
- FairCLIP lowers measured bias; it does not remove all bias. The gain is smaller for age, and it transfers only weakly to FACET.
- `results/fairclip` holds the ablation with seed 42 on all backbones and with seeds 123 and 456 on ViT-B/32. `ABL_SEEDS="42 123 456" bash scripts/4_ablation.sh` runs all three.
- `results/no_fairness_terms` holds the runs with λF = 0.
<!-- The small Custom BaseCLIP model, used in the thesis only to check the data pipeline, is not part of this repository. -->

## Licence

MIT for the code of this repository, see `LICENSE`. Bundled third-party files are listed in `THIRD_PARTY.md`.
