"""Figures (RO5): t-SNE of FairFace val embeddings before/after FairCLIP coloured by group, bias spectrum (RQ1),
training convergence, and fairness-utility trade-off. Uses saved checkpoints only; no fitting on test data."""
import os, csv, json, glob, argparse, torch, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", default="ViT-B/32"); ap.add_argument("--seed", default="42"); a = ap.parse_args()
bb = C.bbs(a.backbone); R = C.PATH["results"]; F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
try: from sklearn.manifold import TSNE; emb2d, meth = (lambda X: TSNE(2, init="pca", random_state=0).fit_transform(X)), "t-SNE"
except ImportError:
    emb2d, meth = (lambda X: (X - X.mean(0)) @ np.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2].T), "PCA"
    print("scikit-learn not installed: using PCA instead of t-SNE (pip install scikit-learn for t-SNE)")
d = torch.load(f"{C.PATH['cache']}/{bb}/fairface_val.pt"); rng = np.random.RandomState(0); idx = rng.choice(len(d["emb"]), 3000, replace=False)
names = {"gender": C.GENDER, "age": ["young", "middle-aged", "old"], "race": C.RACE}
fig, ax = plt.subplots(3, 2, figsize=(10, 14))
for i, at in enumerate(("gender", "age", "race")):
    p = f"{C.PATH['ckpt']}/{bb}/fairclip_{at}_s{a.seed}.pt"
    if not os.path.exists(p): print("missing", p); continue
    ck = torch.load(p, map_location="cpu"); Ai = C.Adapter(d["emb"].shape[1]); Ai.load_state_dict(ck["img"])
    with torch.no_grad():
        X0 = C.nrm(d["emb"][idx].float()); X1 = C.proj(Ai(X0), ck["B"])
    g = d[at][idx].numpy(); Yall = emb2d(np.concatenate([X0.numpy(), X1.numpy()]))   # ONE embedding for both, comparable axes
    for j, (Y, t) in enumerate(((Yall[:len(idx)], "CLIP"), (Yall[len(idx):], "FairCLIP"))):
        for v, nm in enumerate(names[at]):
            ax[i, j].scatter(Y[g == v, 0], Y[g == v, 1], s=3, alpha=.6, label=nm)
        ax[i, j].set_title(f"{t} — {at} ({meth}, joint fit)"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    ax[i, 0].legend(markerscale=4, fontsize=7)
fig.tight_layout(); fig.savefig(f"{F}/tsne_{bb}.png", dpi=150); plt.close(fig)

sp = list(csv.DictReader(open(f"{R}/spectrum_{bb}.csv")))
fig, ax = plt.subplots(1, 3, figsize=(12, 3))
for i, at in enumerate(("gender", "age", "race")):
    s = [float(r["share"]) for r in sp if r["attr"] == at]; ax[i].bar(range(1, len(s) + 1), s); ax[i].set_title(f"{at}: between-group variance share")
    ax[i].set_xlabel("bias direction")
fig.tight_layout(); fig.savefig(f"{F}/spectrum_{bb}.png", dpi=150); plt.close(fig)

T = json.load(open(f"{R}/training_{bb}.json"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
for i, at in enumerate(("gender", "age", "race")):
    for k, v in T.items():
        if k.startswith(f"fairclip_{at}_s"):
            ep = [l["ep"] for l in v["log"]]
            for key, ls in (("clip", "-"), ("fair", "--"), ("task", ":")): ax[i].plot(ep, [l.get(key, np.nan) for l in v["log"]], ls, label=f"{key} {k[-4:]}")
    ax[i].set_title(f"{at}: epoch-average losses"); ax[i].set_xlabel("epoch")
ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(f"{F}/convergence_{bb}.png", dpi=150); plt.close(fig)

rows = list(csv.DictReader(open(f"{R}/metrics_{bb}.csv")))
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return np.nan
get = lambda ds, at, m, k: np.nanmean([num(r.get(k)) for r in rows if (r["dataset"], r["attr"], r["method"]) == (ds, at, m)] or [np.nan])
fig, ax = plt.subplots(figsize=(5, 4))
for m, mk in (("clip", "o"), ("posthoc", "s"), ("fairclip+noproj", "^"), ("fairclip", "*")):
    for at in ("gender", "age", "race"):
        ax.scatter(get("fairface_val", at, m, "DPG"), get("utility", at, m, "Flickr_I2T@5"), marker=mk, s=60, label=f"{m} {at}")
ax.set_xlabel("DPG (lower = fairer)"); ax.set_ylabel("Flickr TR@5"); ax.legend(fontsize=6); fig.tight_layout()
fig.savefig(f"{F}/tradeoff_{bb}.png", dpi=150); plt.close(fig)
print("WROTE", F)
