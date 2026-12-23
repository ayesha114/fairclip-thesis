# Zhang et al. method (DebiasedCLIP + their loss, alpha=0.3) trained with FairCLIP's settings
import os, sys, json, time, argparse, random, numpy as np, torch, clip
from torch.utils.data import DataLoader, random_split
from clip_debiasing.datasets import FairFaceDebiasing_Gender, FairFaceDebiasing_Age, FairFaceDebiasing_Race
from clip_debiasing.models.model_vl_debiasing import DebiasedCLIP
from train import train as zhang_epoch          # Zhang's own epoch loop, unchanged

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attribute", required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone", default="ViT-B/32"); ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--val_frac", type=float, default=0.1)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); dev = torch.device("cuda")
    out = f"exp_fs/FS_{a.backbone.replace('/','_')}_{a.attribute}_s{a.seed}"
    if os.path.exists(f"{out}/DONE"): print("SKIP", out); return
    os.makedirs(out, exist_ok=True)
    DC, arch = DebiasedCLIP, a.backbone
    if a.backbone == "ViT-H/14":
        from clip_debiasing.models.model_vl_debiasing_h_14 import DebiasedCLIP as DC; arch = ("ViT-H-14", "laion2b_s32b_b79k")
    model = DC(arch, device=dev, mlp1_hidden_size=512, mlp2_hidden_size=1024, alpha=0.3).to(dev)
    DS = {"gender": FairFaceDebiasing_Gender, "age": FairFaceDebiasing_Age, "race": FairFaceDebiasing_Race}[a.attribute]
    ds = DS(tokenizer=clip.tokenize, transforms=model.preprocess)
    n_val = int(len(ds) * a.val_frac)
    tr, va = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(a.seed))
    tl = DataLoader(tr, batch_size=a.batch_size, num_workers=4)
    vl = DataLoader(va, batch_size=a.batch_size, num_workers=4)
    opt = torch.optim.Adam(list(model.mlp1.parameters()) + list(model.mlp2.parameters()), lr=a.lr)
    def val_loss(ep):
        model.eval(); tot = n = 0
        with torch.no_grad():
            for b in vl:
                img = b["img"].to(dev); t1 = torch.squeeze(b["text1"].to(dev)); t2 = torch.squeeze(b["text2"].to(dev))
                tot += model(img, t1, t2, ep).item() * img.shape[0]; n += img.shape[0]
        return tot / n
    best, best_ep, bad, start = float("inf"), -1, 0, 0
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt"): opt.load_state_dict(ck["opt"])
        best, best_ep, bad, start = ck["best"], ck["best_ep"], ck["bad"], ck["ep"] + 1
        print(f"RESUME from epoch {start} (best {best:.4f}@{best_ep}, bad {bad})", flush=True)
        if bad >= a.patience: start = a.epochs
    for ep in range(start, a.epochs):
        t0 = time.time(); zhang_epoch(model, tl, opt, epoch=ep, device=dev)
        v = val_loss(ep)
        if v < best:
            best, best_ep, bad = v, ep, 0; torch.save(model.state_dict(), f"{out}/best.pth"); tag = "saved"
        else:
            bad += 1; tag = f"no improvement {bad}/{a.patience}"
        print(f"[{a.attribute} s{a.seed}] epoch {ep} val_loss {v:.4f} best {best:.4f}@{best_ep} {tag} ({(time.time()-t0)/60:.1f} min)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best, "best_ep": best_ep, "bad": bad}, f"{out}/last.pt")
        if bad >= a.patience: print("early stop", flush=True); break
    json.dump({**vars(a), "best_epoch": best_ep, "best_val_loss": best}, open(f"{out}/DONE", "w"), indent=1)
    print("DONE", out, flush=True)

if __name__ == "__main__":
    main()
