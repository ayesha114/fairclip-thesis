# Comparison with Zhang et al.

These files are wrappers. They need the authors' repository, which is not copied here:

```bash
git clone https://github.com/haoyusimon/VL_debiasing
cp zhang_comparison/*.py VL_debiasing/
source scripts/env.sh
cd VL_debiasing
git apply --unidiff-zero ../zhang_comparison/zhang_local_changes.patch
```

| File | Purpose |
|---|---|
| `train_fs.py` | retrains the method of Zhang et al. (their model, loss and epoch loop, alpha 0.3) with a held-out tenth, early stopping and learning rate 1e-5 |
| `eval_fs.py` | evaluates these checkpoints with the authors' `run_eval` (dot product score) |
| `eval_zhang_cos.py` | the same fairness evaluation with normalised embeddings (cosine score) |
| `zhang_local_changes.patch` | small changes to the authors' code: dataset paths from environment variables, command line options, ImageNetV2, newer library versions |
| `eval_fc2_zhang.py` | evaluates CLIP and the FairCLIP checkpoints with the authors' `run_eval` |

```bash
python train_fs.py --attribute gender --backbone ViT-B/32 --batch_size 64 --seed 42
python eval_fs.py
python eval_fc2_zhang.py --backbone ViT-B/32
```

ViT-H/14 was trained with `--batch_size 8` because of the 20 GB GPU. Its age run was ended after epoch 4, and its best checkpoint, from epoch 3, is used.

In the thesis runs, the dataset paths of the authors' code were read from the variables `ZH_FAIRFACE`, `ZH_PROMPT`, `ZH_FACET`, `ZH_UTK`, `ZH_IMNV2`, `ZH_FLICKR_JSON` and `ZH_FLICKR_IMG`. The patch adds them.

The files `results/zhang/FS_*.json` are the retrained models, `ZHANG_*.json` the reproduction with the authors' own settings, and `FC2_ZHANGEVAL_*.jsonl` the FairCLIP models under the authors' evaluation code.

## Settings of the authors

The main paper does not state the learning rate, batch size, number of epochs or alpha. The released `train.py` contains them: Adam, learning rate 5e-6, alpha 0.3, batch size 512, at most 100 epochs with early stopping, seed 42. The thesis lists where its runs differ.
