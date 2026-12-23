"""Balanced-subset MaxSkew/NDKL (extra protocol, reported NEXT TO the standard one, never instead of it).
Every group gets the same number of images (size of the smallest group), 5 fixed random draws (seed 0), Zhang prompts,
top-k = min(1000, half the balanced set). Same methods and checkpoints as evaluate.py; nothing is trained or fitted
on evaluation data. Writes results/balanced_<bb>.csv. evaluate.py is not changed, so no stored result is recomputed."""
import os, csv, glob, argparse, numpy as np, torch
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); a = ap.parse_args()
dev = "cuda"; bb = C.bbs(a.backbone); cd = f"{C.PATH['cache']}/{bb}"; raw = lambda t: t.float().to(dev)
ftr = torch.load(f"{cd}/fairface_train.pt"); tx = {k: raw(v) for k, v in torch.load(f"{cd}/texts.pt").items()}
D = ftr["emb"].shape[1]; TAGS = ("fairclip", "sens-k32")

def methods(attr):
    Bp = C.fit_basis(C.nrm(raw(ftr["emb"])), ftr[attr].to(dev))[0]; Bpt = C.joint(Bp, C.text_basis(C.nrm(tx[f"acc_{attr}"])))
    yield "clip", "-", C.nrm, C.nrm
    yield "posthoc", "-", (lambda e: C.proj(C.nrm(e), Bp)), (lambda t: C.proj(C.nrm(t), Bpt))
    for tag in TAGS:
        for p in sorted(glob.glob(f"{C.PATH['ckpt']}/{bb}/{tag}_{attr}_s*.pt")):
            ck = torch.load(p, map_location=dev); seed = p.rsplit("_s", 1)[1][:-3]
            Ai, At = C.Adapter(D).to(dev), C.Adapter(D).to(dev); Ai.load_state_dict(ck["img"]); At.load_state_dict(ck["txt"])
            dv = lambda t: None if t is None else t.to(dev); B, Bx = dv(ck["B"]), dv(ck["Bx"])
            yield tag, seed, (lambda e, Ai=Ai, B=B: C.proj(Ai(C.nrm(e)), B)), (lambda t, At=At, Bx=Bx: C.proj(At(C.nrm(t)), Bx))

rows = []
for ds in ("fairface_val", "utkface", "facet"):
    if not os.path.exists(f"{cd}/{ds}.pt"): continue
    d = torch.load(f"{cd}/{ds}.pt")
    for attr in ("gender", "age", "race"):
        if attr not in d or not (d[attr] >= 0).any(): continue
        g = d[attr].to(dev); ok = g >= 0; E = raw(d["emb"])[ok]; g = g[ok]; labs = g.unique().tolist()
        if len(labs) < 2: continue
        nmin = min(int((g == l).sum()) for l in labs); rng = np.random.RandomState(0)
        draws = [torch.cat([torch.as_tensor(rng.choice((g == l).nonzero().squeeze(1).cpu().numpy(), nmin, replace=False))
                            for l in labs]).to(dev) for _ in range(5)]
        topb = min(1000, nmin * len(labs) // 2)
        with torch.no_grad():
            for name, seed, fi, ft in methods(attr):
                Z, Q = fi(E), ft(tx["zhang_prompts"])
                r = [C.maxskew_ndkl(Z[i], Q, g[i], topn=topb) for i in draws]
                ms, nd = [x[0] for x in r], [x[1] for x in r]
                rows.append(dict(dataset=ds, attr=attr, method=name, seed=seed, per_group=nmin, topk=topb,
                                 MaxSkewZ_bal=np.mean(ms), MaxSkewZ_bal_std=np.std(ms), NDKLZ_bal=np.mean(nd), NDKLZ_bal_std=np.std(nd)))
        print("BAL", bb, ds, attr, "done", flush=True)
out = f"{C.PATH['results']}/balanced_{bb}.csv"
with open(out + ".tmp", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
os.replace(out + ".tmp", out)
print(f"\n=== {bb} balanced MaxSkewZ (seed mean; lower is better)")
print("dataset/attr".ljust(22), *(m.rjust(10) for m in ("clip", "posthoc") + TAGS))
for ds in ("fairface_val", "utkface", "facet"):
    for attr in ("gender", "age", "race"):
        v = [[r["MaxSkewZ_bal"] for r in rows if (r["dataset"], r["attr"], r["method"]) == (ds, attr, m)] for m in ("clip", "posthoc") + TAGS]
        if any(v): print(f"{ds}/{attr}".ljust(22), *((f"{np.mean(x):10.3f}" if x else "         -") for x in v))
print("BAL_DONE", bb, flush=True)
