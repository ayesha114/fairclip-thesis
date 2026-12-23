"""All 12 metrics (plus diagnostics) in one pass, one code path for every method:
CLIP, post-hoc projection (projection only), FairCLIP adapters without projection (training only), FairCLIP (combined),
and every ablation. Nothing is fitted on evaluation data: projections come from FairFace train / saved checkpoints.
Resume is per metric group: each result file stores a version (code + data + checkpoint); finished groups are kept,
failed or missing groups are computed on the next run, and a changed version recomputes everything for that unit.
A group whose result is NaN/inf counts as failed. A metric that cannot exist for a dataset (e.g. task attribute not
annotated) is stored as the text "NA: <reason>", so it is reported, not hidden."""
import os, csv, json, glob, math, argparse, traceback, torch
import common as C

ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); a = ap.parse_args()
dev = "cuda"; bb = C.bbs(a.backbone); cd = f"{C.PATH['cache']}/{bb}"; raw = lambda t: t.float().to(dev)
FAIR_DS = ["fairface_val", "utkface", "facet"]; UTIL = ["imagenetv2", "flickr_test", "coco_test"]
have = {n for n in FAIR_DS + UTIL + ["fairface_train", "texts"] if os.path.exists(f"{cd}/{n}.pt")}
for n in FAIR_DS + UTIL:
    if n not in have: print("MISSING DATASET", bb, n, "- its metrics are reported as missing", flush=True)
L = {n: torch.load(f"{cd}/{n}.pt") for n in have}
tx = {k: raw(v) for k, v in L["texts"].items()}; ftr = L["fairface_train"]; D = ftr["emb"].shape[1]
CODE = C.code_sig("common.py", "evaluate.py")
RAW = f"{C.PATH['results']}/raw/{bb}"; os.makedirs(RAW, exist_ok=True)

def methods(attr):
    Bp = C.fit_basis(C.nrm(raw(ftr["emb"])), ftr[attr].to(dev))[0]; Bpt = C.joint(Bp, C.text_basis(C.nrm(tx[f"acc_{attr}"])))
    yield "clip", "-", "-", C.nrm, C.nrm
    yield "posthoc", "-", "-", (lambda e: C.proj(C.nrm(e), Bp)), (lambda t: C.proj(C.nrm(t), Bpt))
    for p in sorted(glob.glob(f"{C.PATH['ckpt']}/{bb}/*_{attr}_s*.pt")):
        ck = torch.load(p, map_location=dev); v = C.file_sig(p)
        Ai, At = C.Adapter(D).to(dev), C.Adapter(D).to(dev); Ai.load_state_dict(ck["img"]); At.load_state_dict(ck["txt"])
        dv = lambda t: None if t is None else t.to(dev); B, Bx = dv(ck["B"]), dv(ck["Bx"])
        tag = os.path.basename(p).rsplit(f"_{attr}_s", 1)[0]; seed = p.rsplit("_s", 1)[1][:-3]
        yield tag, seed, v, (lambda e, Ai=Ai, B=B: C.proj(Ai(C.nrm(e)), B)), (lambda t, At=At, Bx=Bx: C.proj(At(C.nrm(t)), Bx))
        if B is not None or Bx is not None:                                          # same checkpoint, projection off
            yield tag + "+noproj", seed, v, (lambda e, Ai=Ai: Ai(C.nrm(e))), (lambda t, At=At: At(C.nrm(t)))

def fairness_groups(d, attr, fi, ft):
    task = C.TASK[attr]; g0 = d[attr].to(dev); ok = g0 >= 0; S = {}
    if not (d[task].to(dev)[ok] >= 0).any():                 # e.g. FACET has no race labels: use another annotated attribute
        task = next((t for t in ("age", "gender", "race") if t not in (attr, task) and t in d and (d[t].to(dev)[ok] >= 0).any()), task)
    def Z():
        if "Z" not in S: S["Z"] = fi(raw(d["emb"]))[ok]
        return S["Z"]
    g, yt = g0[ok], d[task].to(dev)[ok]
    def task_m():
        if not (yt >= 0).any(): return dict.fromkeys(("TaskAcc", "TaskF1", "EOD"), f"NA: {task} not annotated")
        pt = (Z() @ ft(tx[f"acc_{task}"]).T).argmax(1); acc, f1 = C.acc_f1(pt, yt); e = C.eod(pt, yt, g, C.K[task])
        return dict(TaskAcc=acc, TaskF1=f1, EOD="NA: fewer than 10 samples per class and group" if math.isnan(e) else e)
    def attr_m():
        acc, f1 = C.acc_f1((Z() @ ft(tx[f"acc_{attr}"]).T).argmax(1), g); return dict(AttrAcc=acc, AttrF1=f1)
    def skew(q, s=""):
        ms, nd = C.maxskew_ndkl(Z(), ft(tx[q]), g); return {f"MaxSkew{s}": ms, f"NDKL{s}": nd}
    G = {"N": lambda: dict(N=int(ok.sum())), "attr": attr_m, "task": task_m,
         "dpg": lambda: dict(DPG=C.dpg(Z(), ft(tx["eval_probes"]), g)), "rbs": lambda: dict(RBS=C.rbs(Z(), g)),
         "skew": lambda: skew("eval_queries"), "skewZ": lambda: skew("zhang_prompts", "Z")}
    if g.unique().numel() < 2:                                # one group only: group fairness is undefined, not perfect
        na = "NA: fewer than two groups annotated"
        G.update(dpg=lambda: dict(DPG=na), rbs=lambda: dict(RBS=na), skew=lambda: dict(MaxSkew=na, NDKL=na),
                 skewZ=lambda: dict(MaxSkewZ=na, NDKLZ=na), task=lambda: {**task_m(), "EOD": na})   # accuracy/F1 still defined
    return G

def utility_groups(attr, fi, ft):
    def inv2():
        d = L["imagenetv2"]; W = torch.stack([C.nrm(ft(raw(d["cls_txt"][c])).mean(0)) for c in range(d["cls_txt"].shape[0])])
        top = (fi(raw(d["emb"])) @ W.T).topk(5, 1).indices.cpu(); y = d["y"]
        return dict(INv2_top1=100 * (top[:, 0] == y).float().mean().item(), INv2_top5=100 * (top == y[:, None]).any(1).float().mean().item())
    def ret(n, pre):
        d = L[n]; r = C.recall(fi(raw(d["img"])), ft(raw(d["txt"])), d["cap2img"]); return {f"{pre}_{k}": v for k, v in r.items()}
    def align():                                                                     # image/text bias-subspace agreement
        Bi = C.fit_basis(fi(raw(ftr["emb"])), ftr[attr].to(dev))[0]; Bt = C.text_basis(ft(tx[f"acc_{attr}"]))
        return dict(Align="NA: empty bias subspace" if Bi is None or Bt is None else torch.linalg.svdvals(Bi.T @ Bt).mean().item())
    G = {"align": align}
    if "imagenetv2" in have: G["inv2"] = inv2
    if "flickr_test" in have: G["flickr"] = lambda: ret("flickr_test", "Flickr")
    if "coco_test" in have: G["coco"] = lambda: ret("coco_test", "COCO")
    return G

def dump(R, p):
    """Atomic write: an interruption can never leave a half-written result file."""
    json.dump(R, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)

def run_unit(name, ver, groups, after=None):
    """Compute only the metric groups not yet stored for this version; save after every group."""
    p = f"{RAW}/{name}.json"; R = json.load(open(p)) if os.path.exists(p) else {}
    if R.get("ver") != ver: R = {"ver": ver, "metrics": {}, "done": [], "errors": {}}
    def attempt(k, fn):
        try:
            with torch.no_grad(): m = fn()
            bad = [n for n, v in m.items() if isinstance(v, float) and not math.isfinite(v)]
            if bad: raise ValueError(f"non-finite value for {bad}")
            R["metrics"].update(m); R["errors"].pop(k, None)
            print(f"METRIC {name} [{k}] " + "  ".join(f"{n}={v:.4f}" if isinstance(v, float) else f"{n}={v}" for n, v in m.items()), flush=True); return True
        except Exception as e:
            R["errors"][k] = f"{type(e).__name__}: {e}"; traceback.print_exc(); return False
    for k, fn in groups.items():
        if k not in R["done"] and attempt(k, fn): R["done"].append(k)
        dump(R, p)
    if after: attempt("able", lambda: after(R["metrics"])); dump(R, p)
    if R["errors"]: print("FAILED METRICS", name, R["errors"], flush=True)
    return R

def able(m, U):
    """Zhang et al.: harmonic mean of exp(-MaxSkew) and ImageNet top-1, in percent."""
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
    if not (fin(m.get("MaxSkewZ")) and fin(U.get("INv2_top1"))): raise ValueError("ABLE needs numeric MaxSkewZ and INv2_top1")
    t = U["INv2_top1"]; return {"ABLE": 0.0 if t == 0 else 100 * 2 / (1 / math.exp(-m["MaxSkewZ"]) + 100 / t)}

live = set()                                             # units of the current checkpoints; older files are ignored
for attr in ("gender", "age", "race"):
    for name, seed, mver, fi, ft in methods(attr):
        uv = C.sig([CODE, C.data_sig(a.backbone, *UTIL, "fairface_train", "texts"), mver])
        live.add(u := f"utility__{attr}__{name}__s{seed}"); U = run_unit(u, uv, utility_groups(attr, fi, ft))["metrics"]
        for dn in FAIR_DS:
            if dn not in have: continue                                                  # dataset absent: reported by report.py
            if not (L[dn][attr] >= 0).any(): print("NA", dn, attr, "not annotated in this dataset", flush=True); continue
            v = C.sig([CODE, C.data_sig(a.backbone, dn, "fairface_train", "texts"), mver, U.get("INv2_top1")])
            live.add(u := f"{dn}__{attr}__{name}__s{seed}")
            run_unit(u, v, fairness_groups(L[dn], attr, fi, ft),
                     after=(lambda m: able(m, U)) if dn == "fairface_val" else None)
        print("DONE", bb, attr, name, seed, flush=True)

# ---------- one table per backbone: every unit, every metric, plus errors ----------
rows = []
stale = [p for p in glob.glob(f"{RAW}/*.json") if os.path.basename(p)[:-5] not in live]
if stale: print("IGNORED", len(stale), "result files of deleted/renamed checkpoints", flush=True)
for u in sorted(live):
    ds, attr, method, seed = u.split("__"); R = json.load(open(f"{RAW}/{u}.json"))
    rows.append(dict(dataset=ds, attr=attr, method=method, seed=seed[1:], errors="; ".join(f"{k}: {v}" for k, v in R["errors"].items()), **R["metrics"]))
cols = ["dataset", "attr", "method", "seed"] + sorted({k for r in rows for k in r} - {"dataset", "attr", "method", "seed", "errors"}) + ["errors"]
with open(f"{C.PATH['results']}/metrics_{bb}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
with open(f"{C.PATH['results']}/spectrum_{bb}.csv", "w", newline="") as f:     # RQ1: between-group variance per direction
    w = csv.writer(f); w.writerow(["attr", "direction", "share"])
    for attr in ("gender", "age", "race"):
        for i, s in enumerate(C.fit_basis(C.nrm(raw(ftr["emb"])), ftr[attr].to(dev))[1]): w.writerow([attr, i + 1, round(s, 4)])
with open(f"{C.PATH['results']}/training_{bb}.json", "w") as f:                 # cost and convergence of every checkpoint
    json.dump({os.path.basename(p)[:-3]: {k: v for k, v in torch.load(p, map_location="cpu").items() if k in ("cost", "log", "args", "heldout", "ver")}
               for p in sorted(glob.glob(f"{C.PATH['ckpt']}/{bb}/*.pt"))}, f, indent=1, default=float)
print("EVAL_DONE", bb, "units:", len(rows), "with errors:", sum(bool(r["errors"]) for r in rows), flush=True)
