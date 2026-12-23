"""FairCLIP training on cached CLIP features (frozen CLIP, trainable residual adapters on both encoders).
Components: image bias subspace (SVD of group centroids, refitted every epoch on adapted features), text bias subspace,
cross-modal Procrustes alignment, training-time projection, fairness-aware contrastive loss (Flickr30k + COCO train)
with adaptive temperature, first/second-moment group losses, retrieval-skew and probe-parity losses (training texts
only), group-balanced task loss on true labels, alignment anchor to pretrained CLIP."""
import os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True); ap.add_argument("--attr", required=True); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--fair", type=float, default=1.0, help="scale of all fairness terms")
ap.add_argument("--keep", type=float, default=1.0, help="alignment anchor weight")
ap.add_argument("--task", type=float, default=1.0, help="task-preservation weight")
ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--per_group", type=int, default=64); ap.add_argument("--pair_bs", type=int, default=256)
ap.add_argument("--no", default="", help="ablation, comma list of: mean,cov,retr,dpg,proc,task,keep,adatemp, "
                "trainproj (no projection during training; saved projection used at inference), "
                "infproj (projection during training, none at inference), "
                "txtdeb (image-only debiasing), imgdeb (text-only debiasing)")
ap.add_argument("--tag", default="fairclip")
a = ap.parse_args(); NO = set(filter(None, a.no.split(",")))
if "imgdeb" in NO: NO |= {"mean", "cov", "proc"}        # text-only: image adapter frozen at identity, no image projection
if "txtdeb" in NO: NO |= {"proc"}                        # image-only: text adapter frozen at identity, no text projection
VER = {"code": C.code_sig("common.py", "train.py"), "data": C.data_sig(a.backbone, "fairface_train", "flickr_train", "coco_train", "texts")}
assert "missing" not in VER["data"].values(), f"run cache.py first: {VER['data']}"
out = f"{C.PATH['ckpt']}/{C.bbs(a.backbone)}/{a.tag}_{a.attr}_s{a.seed}.pt"
if os.path.exists(out):
    old = torch.load(out, map_location="cpu")
    if old["args"] == vars(a) and old.get("ver") == VER: print("UP TO DATE", out); raise SystemExit
os.makedirs(os.path.dirname(out), exist_ok=True)
PART = out + ".part"                                     # end-of-epoch state, for resuming an interrupted run
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"
cd = f"{C.PATH['cache']}/{C.bbs(a.backbone)}"; ld = lambda n: torch.load(f"{cd}/{n}.pt")
ff, fl, co, tx = ld("fairface_train"), ld("flickr_train"), ld("coco_train"), ld("texts")
f32 = lambda t: C.nrm(t.float().to(dev))
h16 = lambda t: C.nrm(t.float()).half().to(dev)          # large pools stay fp16 on the GPU; batches are cast to fp32
at = lambda E, i: C.nrm(E[i].float())

# ---------- data: 10% of FairFace train and 1000 train images (Flickr+COCO) held out for selection; no test data ----------
Ef, g, y = h16(ff["emb"]), ff[a.attr].to(dev), ff[C.TASK[a.attr]].to(dev)
perm = np.random.RandomState(0).permutation(len(Ef)); ho_f, tr_f = perm[:len(Ef) // 10], perm[len(Ef) // 10:]
tr_f = tr_f[(g[tr_f] >= 0).cpu().numpy()]
Ei, Ec = torch.cat([h16(fl["img"]), h16(co["img"])]), torch.cat([h16(fl["txt"]), h16(co["txt"])])
c2i_l = list(fl["cap2img"]) + [i + len(fl["img"]) for i in co["cap2img"]]; c2i = torch.tensor(c2i_l, device=dev)
ho_img = set(np.random.RandomState(0).permutation(len(Ei))[:1000].tolist())
caps = {}
for j, i in enumerate(c2i_l):
    if i not in ho_img: caps.setdefault(i, []).append(j)
tr_img = torch.tensor(sorted(caps), device=dev)
cap_tab = torch.full((len(Ei), max(map(len, caps.values()))), -1, dtype=torch.long, device=dev)   # image -> its captions
for i, js in caps.items(): cap_tab[i, :len(js)] = torch.tensor(js)
n_cap = (cap_tab >= 0).sum(1)
Tq, Tp, Tt, Ta = f32(tx["train_queries"]), f32(tx["train_probes"]), f32(tx[f"acc_{C.TASK[a.attr]}"]), f32(tx[f"acc_{a.attr}"])
BT0 = C.text_basis(Ta)                                   # FIXED text bias subspace of pretrained CLIP attribute prompts
groups = g[tr_f].unique().tolist(); Kg = len(groups)
by_group = {v: torch.tensor(tr_f[(g[tr_f] == v).cpu().numpy()], device=dev) for v in groups}

D = Ef.shape[1]; Ai, At = C.Adapter(D).to(dev), C.Adapter(D).to(dev)
frozen = [m for m, k in ((Ai, "imgdeb"), (At, "txtdeb")) if k in NO]   # zero-initialised adapter = identity, kept frozen
for m in frozen: m.requires_grad_(False)
params = [p for m in (Ai, At) if m not in frozen for p in m.parameters()]
steps_ep = len(tr_f) // (a.per_group * Kg); total = steps_ep * a.epochs
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)

@torch.no_grad()
def refit():
    Z = torch.cat([Ai(at(Ef, torch.tensor(tr_f[i:i + 8192], device=dev))) for i in range(0, len(tr_f), 8192)])
    tf = torch.tensor(tr_f, device=dev); return C.fit_basis(C.resid(Z, y[tf]), g[tf])[0]      # class-conditional subspace

def bases(B, Bt):
    """(image basis, text basis) for the active variant."""
    if "imgdeb" in NO: return None, Bt
    if "txtdeb" in NO: return B, None
    return B, (B if "proc" in NO else C.joint(B, Bt))

def group_losses(Z, gb):
    mus = torch.stack([Z[gb == v].mean(0) for v in groups]); mu = mus.mean(0)
    covs = [torch.cov((Z[gb == v] - mus[i]).T) for i, v in enumerate(groups)]; cbar = sum(covs) / Kg
    return ((mus - mu) ** 2).sum(1).mean(), sum(((c - cbar) ** 2).sum() for c in covs) / Kg

def losses(B):
    idx = torch.cat([by_group[v][torch.randint(len(by_group[v]), (a.per_group,), device=dev)] for v in groups])
    gb, yb, x_raw = g[idx], y[idx], at(Ef, idx); xa = Ai(x_raw)
    Bt = BT0                                                                         # fixed reference (not trainable)
    Bi, Bx = bases(B, Bt) if "trainproj" not in NO else (None, None)
    Pi, Pt = (lambda z: C.proj(z, Bi)), (lambda z: C.proj(z, Bx))
    zf = Pi(xa)
    im = tr_img[torch.randperm(len(tr_img), device=dev)[:a.pair_bs]]                 # unique images, one caption each
    cj = cap_tab[im, (torch.rand(len(im), device=dev) * n_cap[im]).long()]
    ii, cc = at(Ei, im), at(Ec, cj); zi, zt = Pi(Ai(ii)), Pt(At(cc))
    L = {}; L["mean"], L["cov"] = group_losses(C.resid(zf, yb), gb)                  # class-conditional group statistics
    xr = C.resid(xa, yb); L["proc"] = C.procrustes_gap(C.text_basis(torch.stack([xr[gb == v].mean(0) for v in groups])), Bt)
    pimg = F.softmax(zf @ Pt(At(Tq)).T / 0.05, dim=0)                                # retrieval distribution per query
    mass = torch.stack([pimg[gb == v].sum(0) for v in groups])                      # [K, queries]
    L["retr"] = (mass * (mass.clamp(min=1e-8).log() - np.log(1 / Kg))).sum(0).mean()
    pp = F.softmax(zf @ Pt(At(Tp)).T / 0.01, dim=1)
    m_g = torch.stack([pp[gb == v].mean(0) for v in groups]); L["dpg"] = ((m_g - m_g.mean(0)) ** 2).sum(1).mean()
    tau = 0.07 if "adatemp" in NO or "mean" not in init else float(torch.clamp(0.07 * (1 + 0.5 * (L["mean"].detach() / init["mean"])), 0.01, 0.5))
    lg = zi @ zt.T / tau; ar = torch.arange(len(lg), device=dev)
    L["clip"] = (F.cross_entropy(lg, ar) + F.cross_entropy(lg.T, ar)) / 2
    L["keep"] = ((1 - (xa * x_raw).sum(1)).mean() + (1 - (zi * ii).sum(1)).mean() + (1 - (zt * cc).sum(1)).mean()) / 3
    ce = F.cross_entropy(zf @ Pt(At(Tt)).T / 0.01, yb.clamp(min=0), reduction="none")
    per = torch.stack([ce[(gb == v) & (yb >= 0)].mean() for v in groups if ((gb == v) & (yb >= 0)).any()])
    L["task"] = per.mean() + (per.std() if len(per) > 1 else 0)                     # group-balanced, true labels
    return L, tau

def power():
    """Whole-GPU board power in watts (pynvml via torch, else nvidia-smi); energy = mean power x training time."""
    try: return torch.cuda.power_draw() / 1000
    except Exception: pass
    try:
        import subprocess; i = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        return float(subprocess.run(["nvidia-smi", "-i", i, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception: return float("nan")

FAIR = [k for k in ("mean", "cov", "retr", "dpg", "proc") if k not in NO]
init = {}; log, bad, watts, ep0, done_s = [], 0, [], 0, 0.0
if os.path.exists(PART) and (S := torch.load(PART, map_location=dev, weights_only=False))["args"] == vars(a) and S["ver"] == VER:
    Ai.load_state_dict(S["img"]); At.load_state_dict(S["txt"]); opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"])
    init, log, bad, watts, ep0, done_s = S["init"], S["log"], S["bad"], S["watts"], S["ep"] + 1, S["train_s"]
    torch.set_rng_state(S["rng"][0].cpu()); torch.cuda.set_rng_state(S["rng"][1].cpu()); np.random.set_state(S["rng"][2])
    print(f"RESUMED {out} from epoch {ep0}", flush=True)
else:
    with torch.no_grad():                                  # scale of each fairness term for pretrained CLIP, 20 batches
        B0 = None if "trainproj" in NO else refit(); W = [losses(B0)[0] for _ in range(20)]
        init = {k: max(float(sum(w[k] for w in W) / 20), 1e-4) for k in FAIR + ["mean"]}
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
for ep in range(ep0, a.epochs):
    B = None if "trainproj" in NO else refit(); acc = {}; n = 0
    for st in range(steps_ep):
        L, tau = losses(B)
        fair = sum(L[k] / init[k] for k in FAIR)
        loss = L["clip"] + a.fair * fair + (0 if "keep" in NO else a.keep * L["keep"]) + (0 if "task" in NO else a.task * L["task"])
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
                for k, v in dict(L, loss=loss, fair=fair).items(): acc[k] = acc.get(k, 0) + float(v.detach() if torch.is_tensor(v) else v)
                n += 1
            else: bad += 1
        else: bad += 1
        sch.step()
        assert bad <= 20, f"{bad} non-finite steps: stopping, check data/settings"
        if st % 50 == 0: watts.append(power())
    log.append(dict(ep=ep, tau=tau, steps=n, **{k: v / max(n, 1) for k, v in acc.items()}))     # epoch averages
    print(log[-1], flush=True)
    torch.save({"img": Ai.state_dict(), "txt": At.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "ep": ep,
                "init": init, "log": log, "bad": bad, "watts": watts, "train_s": done_s + time.time() - t0, "args": vars(a), "ver": VER,
                "rng": (torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state())}, PART + ".tmp")
    os.replace(PART + ".tmp", PART)
train_s = done_s + time.time() - t0; w = float(np.nanmean(watts)) if watts and not np.all(np.isnan(watts)) else float("nan")

# ---------- final bases + held-out selection metrics (training texts only) ----------
with torch.no_grad():
    Bi, Bx = (None, None) if "infproj" in NO else bases(refit(), BT0)
    x10 = at(Ef, torch.arange(10000, device=dev)); torch.cuda.synchronize(); t1 = time.time()
    [C.proj(Ai(x10), Bi) for _ in range(10)]; torch.cuda.synchronize()
    infer_ms = (time.time() - t1) * 100                                              # ms per 10k embeddings
    hf = torch.tensor(ho_f, device=dev); gh = g[hf]
    hims = torch.tensor(sorted(ho_img), device=dev); keep = torch.isin(c2i, hims)
    def held(fi, ft, Bi, Bx):
        Z = C.proj(fi(at(Ef, hf)), Bi); ms, nd = C.maxskew_ndkl(Z, C.proj(ft(Tq), Bx), gh)
        I = C.proj(fi(at(Ei, hims)), Bi); T = C.proj(ft(at(Ec, keep.nonzero().squeeze(1))), Bx)
        remap = {v: k for k, v in enumerate(hims.tolist())}
        r = C.recall(I, T, [remap[v] for v in c2i[keep].tolist()])
        acc = C.acc_f1((Z @ C.proj(ft(Tt), Bx).T).argmax(1), y[hf])[0]                # held-out task accuracy (train labels)
        return dict(DPG=C.dpg(Z, C.proj(ft(Tp), Bx), gh), MaxSkew=ms, NDKL=nd, R5=(r["I2T@5"] + r["T2I@5"]) / 2, TaskAcc=100 * acc)
    ident = lambda z: z
    clip_ho = held(ident, ident, None, None); fc_ho = held(Ai, At, Bi, Bx)
cost = dict(train_s=train_s, epochs=a.epochs, steps=total, params=sum(p.numel() for p in params), nonfinite_steps=bad,
            peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, avg_watts=w, energy_wh=w * train_s / 3600, infer_ms_per_10k=infer_ms)
os.makedirs(os.path.dirname(out), exist_ok=True)
cpu = lambda t: None if t is None else t.cpu()
torch.save({"img": Ai.state_dict(), "txt": At.state_dict(), "B": cpu(Bi), "Bx": cpu(Bx), "args": vars(a), "ver": VER,
            "log": log, "cost": cost, "heldout": {"clip": clip_ho, "fairclip": fc_ho}}, out + ".tmp")
os.replace(out + ".tmp", out)
os.remove(PART) if os.path.exists(PART) else None
print("SAVED", out, json.dumps({"clip": clip_ho, "fairclip": fc_ho, "cost": cost}), flush=True)
