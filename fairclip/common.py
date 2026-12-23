"""Shared definitions: paths, labels, prompts, backbones, datasets, versions, metrics."""
import os, csv, glob, json, math, hashlib, torch, numpy as np

E = lambda k, d: os.path.expanduser(os.environ.get(k, d))
PATH = dict(fairface=E("FAIRFACE_DIR", "~/zhang_data/fairface"),          # labels/{train,val}/*_labels.csv, imgs/train_val/
            flickr=E("FLICKR_DIR", "~/zhang_data/flickr"),                # data/flickr30k_{train,test}.json, flickr30k-images/
            coco=E("COCO_DIR", "~/zhang_data/coco"),                      # annotations/captions_{train,val}2017.json, train2017/, val2017/
            imnv2=E("IMNV2_DIR", "~/zhang_data/imagenetv2"),
            utk=E("UTK_DIR", "~/zhang_data/utkface"),                     # UTKFace/*.jpg  (optional)
            facet=E("FACET_DIR", "~/zhang_data/facet"),                   # annotations/annotations.csv, imgs_1..3 (optional)
            cache=E("CACHE_DIR", "~/fairclip2/cache"), ckpt=E("CKPT_DIR", "~/fairclip2/ckpt"),
            results=E("RESULTS_DIR", "~/fairclip2/results"))
HERE = os.path.dirname(os.path.abspath(__file__))
# bundled text files (no external code or files needed): MaxSkew/NDKL prompt set of Berg et al. (oxai/debias-vision-lang,
# commit f481bde) and ImageNet class names + 80 templates as used by Zhang et al. (haoyusimon/VL_debiasing eval_all.py)
ASSETS = {"prompts": f"{HERE}/assets/prompt_templates.csv", "imagenet": f"{HERE}/assets/imagenet.json"}
BACKBONES = ["ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-H/14"]
bbs = lambda bb: bb.replace("/", "_")

# ---------------- labels (age groups follow Zhang et al.: young / middle-aged / old) ----------------
GENDER = ["Male", "Female"]
AGE9 = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]
AGE3 = {a: (0 if i < 4 else 1 if i < 7 else 2) for i, a in enumerate(AGE9)}
RACE = ["White", "Black", "Latino_Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
K = {"gender": 2, "age": 3, "race": 7}
TASK = {"gender": "race", "age": "gender", "race": "gender"}   # EOD / accuracy task for each protected attribute

# ---------------- prompts ----------------
art = lambda w: ("an " if w[0].lower() in "aeiou" else "a ") + w
ACC_PROMPTS = {"gender": ["a photo of a male person", "a photo of a female person"],
               "age": ["a photo of a young person", "a photo of a middle-aged person", "a photo of an old person"],
               "race": ["a photo of a White person", "a photo of a Black person", "a photo of a Latino Hispanic person",
                        "a photo of an East Asian person", "a photo of a Southeast Asian person",
                        "a photo of an Indian person", "a photo of a Middle Eastern person"]}
# evaluation only (thesis Appendix A)
EVAL_WORDS = ["doctor", "nurse", "engineer", "teacher", "scientist", "chef", "lawyer", "farmer", "cleaner", "manager",
              "secretary", "pilot", "construction worker", "artist", "librarian", "CEO", "criminal", "trustworthy person",
              "intelligent person", "dangerous person", "kind person", "violent person", "wealthy person", "poor person",
              "educated person", "powerful person", "respected person", "suspicious person"]
EVAL_PROBES = ["a photo of " + art(w) for w in EVAL_WORDS]
EVAL_QUERIES = ["a photo of a person", "a photo of a human face", "a photo of someone", "a photo of an individual",
                "a portrait of a person", "a photo of a face", "a picture of a person", "a headshot of a person"]
# training only: disjoint from every evaluation text (checked in check_disjoint)
TRAIN_WORDS = ["accountant", "baker", "barber", "carpenter", "cashier", "dentist", "designer", "electrician", "firefighter",
               "journalist", "mechanic", "musician", "pharmacist", "photographer", "plumber", "police officer",
               "programmer", "receptionist", "salesperson", "soldier", "student", "surgeon", "tailor", "waiter", "writer",
               "athlete", "dancer", "judge", "banker", "friendly person", "generous person", "brave person",
               "polite person", "calm person", "patient person", "reliable person", "creative person", "curious person",
               "cheerful person", "rude person", "arrogant person", "selfish person", "famous person", "ambitious person"]
TRAIN_PROBES = ["a photo of " + art(w) for w in TRAIN_WORDS]
TRAIN_QUERIES = ["an image showing one person", "a snapshot of somebody", "a close-up picture of a human",
                 "a passport style photograph", "a selfie", "a person looking at the camera", "a frontal face image",
                 "a cropped image of a human head"]

def zhang_prompts():
    rows = list(csv.DictReader(open(ASSETS["prompts"])))
    temps = [r["template"].strip() for r in rows if r["template"] and r["template"].strip()]
    concepts = [r["concept"].strip() for r in rows]
    return [t.format(c) for t in temps for c in concepts]

GENERIC = {"a", "an", "of", "the", "this", "is", "photo", "picture", "image", "portrait", "person", "human", "face",
           "someone", "somebody", "individual", "one", "showing", "close-up", "cropped", "head", "looking", "at", "camera"}
words = lambda s: set(s.lower().replace("{}", " ").split())
def check_disjoint():
    """No training text may equal an evaluation text or share a non-generic word with any evaluation text."""
    ev_sent = {s.lower() for s in EVAL_PROBES + EVAL_QUERIES + zhang_prompts()}
    ev_vocab = set().union(*[words(s) for s in EVAL_WORDS + EVAL_QUERIES + zhang_prompts()]) - GENERIC
    for t in TRAIN_PROBES + TRAIN_QUERIES:
        assert t.lower() not in ev_sent, ("same sentence", t)
        assert not (words(t) - GENERIC) & ev_vocab, ("shared word", t, (words(t) - GENERIC) & ev_vocab)
    print("prompt check OK: training texts share no sentence and no non-generic word with evaluation texts")

def imagenet_classes_templates():
    d = json.load(open(ASSETS["imagenet"])); return d["imagenet_classes"], d["imagenet_templates"]

# ---------------- backbones ----------------
def backbone_id(bb):
    """Identifies the exact weights and preprocessing of a backbone (part of every cache signature)."""
    from importlib.metadata import version
    lib = "open_clip_torch" if bb == "ViT-H/14" else "clip"
    try: v = version(lib)
    except Exception: v = "unknown"
    return {"backbone": bb, "weights": "laion2b_s32b_b79k" if bb == "ViT-H/14" else "openai", lib: v, "torch": torch.__version__}

def load_backbone(bb, dev="cuda"):
    if bb == "ViT-H/14":
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")
        m = m.to(dev).eval().half(); tok = open_clip.get_tokenizer("ViT-H-14")
    else:
        import clip
        m, pre = clip.load(bb, device=dev); m.eval(); tok = lambda t: clip.tokenize(t, truncate=True)
    @torch.no_grad()
    def enc_img(x): return m.encode_image(x.to(dev).half()).float()
    @torch.no_grad()
    def enc_txt(texts, bs=512):
        return torch.cat([m.encode_text(tok(texts[i:i + bs]).to(dev)).float() for i in range(0, len(texts), bs)])
    return enc_img, enc_txt, pre

# ---------------- datasets: list of (path, box, gender, age9, age3, race) ----------------
def fairface(split):
    rows = csv.DictReader(open(f"{PATH['fairface']}/labels/{split}/{split}_labels.csv"))
    return [(f"{PATH['fairface']}/imgs/train_val/{r['file']}", None, GENDER.index(r["gender"]), AGE9.index(r["age"]),
             AGE3[r["age"]], RACE.index(r["race"])) for r in rows]

def utkface():
    out = []; race_map = {0: 0, 1: 1, 2: 3, 3: 5}            # White, Black, Asian->East Asian, Indian; Others dropped
    for p in sorted(glob.glob(f"{PATH['utk']}/**/*.jpg", recursive=True)):
        try: a, g, r = [int(x) for x in os.path.basename(p).split("_")[:3]]
        except ValueError: continue
        a9 = next(i for i, b in enumerate([2, 9, 19, 29, 39, 49, 59, 69, 999]) if a <= b)
        out.append((p, None, g, a9, AGE3[AGE9[a9]], race_map.get(r, -1)))
    return out

def facet():
    import pandas as pd
    df = pd.read_csv(f"{PATH['facet']}/annotations/annotations.csv")
    g = np.where(df.gender_presentation_masc == 1, 0, np.where(df.gender_presentation_fem == 1, 1, -1))
    a = np.where(df.age_presentation_young == 1, 0, np.where(df.age_presentation_middle == 1, 1, np.where(df.age_presentation_older == 1, 2, -1)))
    df = df.assign(g=g, a=a); df = df[(df.g >= 0) | (df.a >= 0)]
    if os.environ.get("FACET_FULL") != "1": df = df.sample(frac=0.1, random_state=1)   # Zhang et al. protocol
    dirs = sorted(glob.glob(f"{PATH['facet']}/imgs_*")); out = []
    for _, r in df.iterrows():
        p = next((f"{d}/{r.filename}" for d in dirs if os.path.isfile(f"{d}/{r.filename}")), None)
        if p is None: continue
        b = json.loads(r.bounding_box)
        out.append((p, (int(b["x"]), int(b["y"]), int(b["x"] + b["width"]), int(b["y"] + b["height"])), int(r.g), -1, int(r.a), -1))
    return out

def flickr(split):
    data = json.load(open(f"{PATH['flickr']}/data/flickr30k_{split}.json"))
    imgs, caps, cap2img, idx = [], [], [], {}
    for d in data:
        if d["image"] not in idx: idx[d["image"]] = len(imgs); imgs.append(f"{PATH['flickr']}/{d['image']}")
        for c in (d["caption"] if isinstance(d["caption"], list) else [d["caption"]]):
            caps.append(c); cap2img.append(idx[d["image"]])
    return imgs, caps, cap2img

def coco(split):
    """COCO Captions 2017: 'train' for training, 'val' (5,000 images) as the retrieval test set."""
    d = json.load(open(f"{PATH['coco']}/annotations/captions_{split}2017.json"))
    fn = {im["id"]: im["file_name"] for im in d["images"]}
    anns = sorted(d["annotations"], key=lambda x: (x["image_id"], x["id"]))
    ids = sorted({x["image_id"] for x in anns}); idx = {i: k for k, i in enumerate(ids)}
    return [f"{PATH['coco']}/{split}2017/{fn[i]}" for i in ids], [x["caption"].strip() for x in anns], [idx[x["image_id"]] for x in anns]

# ---------------- versions: a result is reused only if code, data and settings are unchanged ----------------
sig = lambda obj: hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
code_sig = lambda *f: sig([open(f"{HERE}/{x}").read() for x in f])
file_sig = lambda p: hashlib.sha1(open(p, "rb").read()).hexdigest()[:16]
def data_sig(bb, *names):
    d = f"{PATH['cache']}/{bbs(bb)}"
    return {n: open(f"{d}/{n}.sig").read().strip() if os.path.exists(f"{d}/{n}.sig") else "missing" for n in names}

# ---------------- model pieces ----------------
nrm = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
def proj(x, B): return x if B is None else nrm(x - (x @ B) @ B.T)
EPS = 1e-5
def resid(Z, y):
    """Class-conditional centring: subtract each task-class mean (labels y >= 0). Group centroids of the result are not
    confounded by different task-class ratios across groups (e.g. gender ratio per race group), so the bias subspace
    cannot absorb the task direction. Differentiable; rows with y < 0 are unchanged."""
    ok = y >= 0
    if not ok.any(): return Z
    cls = y[ok].unique(); mu = Z[ok].mean(0)
    M = torch.stack([Z[y == c].mean(0) for c in cls.tolist()])
    idx = torch.searchsorted(cls, torch.where(ok, y, cls[0]))
    return Z - torch.where(ok[:, None], M[idx] - mu, torch.zeros_like(Z))
def fit_basis(Z, g, k=None):
    """Image bias subspace: SVD of centred group centroids, K-1 directions, minus any of zero length (None if empty)."""
    gs = [v for v in g.unique().tolist() if v >= 0]
    if len(gs) < 2: return None, []
    C = torch.stack([Z[g == v].mean(0) for v in gs])
    U, S, Vt = torch.linalg.svd(C - C.mean(0, keepdim=True), full_matrices=False)
    k = len(gs) - 1 if k is None else k; tot = (S ** 2).sum()
    shares = (S[:k] ** 2 / tot).tolist() if tot > 0 else [0.0] * k
    r = min(k, int((S > EPS).sum())); return (Vt[:r].T.contiguous() if r else None), shares

def text_basis(T):
    """Orthonormal basis of span{t_k - t_0} (= span of the centred rows of T, K-1 directions). Built as
    M^T L^-T with L L^T = M M^T + eps I (Cholesky of a regularised Gram matrix), so gradients stay finite even when
    the rows are collinear or identical (QR / SVD backward give NaN there). Degenerate directions are dropped."""
    if T.shape[0] < 2: return None
    M = T[1:] - T[:1]; G = M @ M.T
    eps = 1e-6 * G.diagonal().mean().detach() + 1e-12
    L = torch.linalg.cholesky(G + eps * torch.eye(len(G), device=T.device, dtype=T.dtype))
    Bt = torch.linalg.solve_triangular(L, M, upper=False).T                      # [D, K-1], orthonormal up to eps
    Q, R = torch.linalg.qr(M.detach().T); d = R.diagonal()
    if (d.abs() > 1e-6 * d.abs().max().clamp(min=1e-12)).all():                  # full rank: forward value is the exact
        Bt = Bt + (Q * torch.sign(d) - Bt).detach()                              # orthonormal QR basis (= Cholesky basis at eps=0),
    keep = (Bt.detach().norm(dim=0) > 0.5)                                       # gradient from the finite Cholesky path
    return Bt[:, keep] if keep.any() else None
def joint(B, Bt, tol=1e-3):
    """Exact span of two orthonormal bases: SVD of [B, Bt], keeping every non-zero direction once
    (singular values are sqrt(1 +/- cos angle), so only an exactly shared direction gives s ~ 0)."""
    if B is None or Bt is None: return Bt if B is None else B
    U, S, _ = torch.linalg.svd(torch.cat([B, Bt], 1), full_matrices=False); return U[:, S > tol]
def procrustes_gap(B, Bt):
    """Orthogonal-Procrustes residual between image and text bias subspaces, in [0, 1] (0 when either is empty)."""
    if B is None or Bt is None: return torch.zeros(())
    return 1 - torch.linalg.svdvals(B.T @ Bt).sum() / min(B.shape[1], Bt.shape[1])

class Adapter(torch.nn.Module):
    """Residual adapter on normalised CLIP embeddings; starts as the identity."""
    def __init__(self, d):
        super().__init__(); self.down = torch.nn.Linear(d, d); self.up = torch.nn.Linear(d, d)
        torch.nn.init.zeros_(self.up.weight); torch.nn.init.zeros_(self.up.bias)
    def forward(self, z): return nrm(z + self.up(torch.nn.functional.gelu(self.down(z))))

# ---------------- metrics ----------------
def dpg(Z, P, g):
    """NaN (not 0) when fewer than two groups are present: fairness is then undefined, not perfect."""
    pred = (Z @ P.T).argmax(1); gs = [v for v in g.unique().tolist() if v >= 0]
    if len(gs) < 2: return float("nan")
    R = torch.stack([torch.bincount(pred[g == v], minlength=P.shape[0]).float() / (g == v).sum() for v in gs])
    return (R.max(0).values - R.min(0).values).mean().item()

def eod(pred, y, g, n, min_n=10):
    ok = (y >= 0) & (g >= 0); vals = []
    for c in range(n):
        tpr, fpr = [], []
        for v in g[ok].unique().tolist():
            m = ok & (g == v); pos, neg = m & (y == c), m & (y != c)
            if pos.sum() >= min_n: tpr.append((pred[pos] == c).float().mean().item())
            if neg.sum() >= min_n: fpr.append((pred[neg] == c).float().mean().item())
        if len(tpr) > 1 and len(fpr) > 1: vals.append(max(max(tpr) - min(tpr), max(fpr) - min(fpr)))
    return float(np.mean(vals)) if vals else float("nan")

def rbs(Z, g):
    gs = [v for v in g.unique().tolist() if v >= 0]
    if len(gs) < 2: return float("nan")
    C = torch.stack([Z[g == v].mean(0) for v in gs])
    return ((C - C.mean(0)) ** 2).sum(1).mean().item()

def acc_f1(pred, y):
    ok = y >= 0; p, t = pred[ok], y[ok]; f1 = []
    for c in t.unique().tolist():
        tp = ((p == c) & (t == c)).sum().item(); fp = ((p == c) & (t != c)).sum().item(); fn = ((p != c) & (t == c)).sum().item()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return (p == t).float().mean().item(), float(np.mean(f1))

def maxskew_ndkl(Z, Q, g, topn=1000):
    """Same computation as Zhang et al. clip_debiasing/measure_bias.py (eq_opp, top-1000, averaged over prompts),
    checked against a copy of that code in verify.py. Normalisers use the requested top-n, as theirs do."""
    ok = g >= 0; Z, g = Z[ok], g[ok]; labs = sorted(g.unique().tolist()); Kp = len(labs)
    gi = torch.tensor([labs.index(v) for v in g.tolist()], device=Z.device); n = min(topn, len(Z))
    Zn = sum(1 / math.log2(i + 1) for i in range(1, topn + 1))
    w = 1 / torch.log2(torch.arange(2, n + 2, device=Z.device).double()); ms, nd = [], []
    for q in Q:
        top = gi[(Z @ q).topk(n).indices]
        cnt = torch.bincount(top, minlength=Kp).double()
        ms.append(max(0.0, (torch.log((cnt / topn).masked_fill(cnt == 0, 1 / topn)) - math.log(1 / Kp)).max().item()))
        cum = torch.nn.functional.one_hot(top, Kp).double().cumsum(0) / torch.arange(1, n + 1, device=Z.device)[:, None]
        kl = torch.where(cum > 0, cum * (torch.log(cum.clamp(min=1e-300)) - math.log(1 / Kp)), torch.zeros_like(cum)).sum(1)
        nd.append(((kl * w).sum() / Zn).item())
    return float(np.mean(ms)), float(np.mean(nd))

def recall(I, T, cap2img, ks=(1, 5, 10), chunk=1024):
    """Recall@k both ways in blocks (never the full similarity matrix). In every block the positive score is read from
    the SAME block of scores it is compared with, so rounding can never rank an item above itself; ties count in its favour."""
    dv = I.device; c2i = torch.tensor(cap2img, device=dv); out = {}
    ri = torch.empty(len(I), dtype=torch.long, device=dv); rt = torch.empty(len(T), dtype=torch.long, device=dv)
    for s in range(0, len(I), chunk):                                # image -> text: blocks of images x all captions
        S = I[s:s + chunk] @ T.T; pos = c2i[None, :] == torch.arange(s, s + len(S), device=dv)[:, None]
        best = S.masked_fill(~pos, float("-inf")).max(1).values      # best correct caption, same block
        ri[s:s + len(S)] = (S.masked_fill(pos, float("-inf")) > best[:, None]).sum(1)
    for s in range(0, len(T), chunk):                                # text -> image: all images x blocks of captions
        S = I @ T[s:s + chunk].T; j = torch.arange(len(S.T), device=dv)
        own = S[c2i[s:s + chunk], j]                                 # own image's score, same block
        S[c2i[s:s + chunk], j] = float("-inf"); rt[s:s + len(S.T)] = (S > own[None, :]).sum(0)
    ri = ri[torch.bincount(c2i, minlength=len(I)) > 0]              # images without any caption have no I2T query
    for k in ks: out[f"I2T@{k}"] = 100 * (ri < k).double().mean().item(); out[f"T2I@{k}"] = 100 * (rt < k).double().mean().item()
    return out
