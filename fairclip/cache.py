"""Encode every image and text once per backbone (raw CLIP features, fp16). Everything else runs on these caches.
Each cache has a .sig file: backbone weights + library versions + the preprocessing pipeline itself + every file's path, size and
modification time + labels/captions + prompt texts. A cache is re-encoded whenever any of these change."""
import os, re, inspect, argparse, torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
import common as C

class Imgs(Dataset):
    def __init__(self, items, pre): self.items, self.pre = items, pre
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, box = self.items[i]; im = Image.open(p)
        try: im.load()
        except OSError:                                  # a few Flickr30k JPEGs miss their last bytes: decode what exists, log it
            print("WARNING truncated image (missing bottom pixels filled grey):", p, flush=True)
            ImageFile.LOAD_TRUNCATED_IMAGES = True; im = Image.open(p); im.load(); ImageFile.LOAD_TRUNCATED_IMAGES = False
        im = im.convert("RGB"); return self.pre(im.crop(box) if box else im)

def main():
    global ENC_SRC                                           # source of the encoding code itself (loader + image reading)
    ENC_SRC = C.sig([inspect.getsource(C.load_backbone), inspect.getsource(Imgs)])
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); a = ap.parse_args()
    out = f"{C.PATH['cache']}/{C.bbs(a.backbone)}"; os.makedirs(out, exist_ok=True)
    M = {}
    def model():
        if not M: M["enc"] = C.load_backbone(a.backbone)
        return M["enc"]
    bs = 256 if a.backbone in ("ViT-B/32", "ViT-B/16") else 64
    def images(items):
        enc_img, _, pre = model(); ld = DataLoader(Imgs(items, pre), batch_size=bs, num_workers=8, pin_memory=True)
        return torch.cat([enc_img(x).half().cpu() for x in ld])
    texts = lambda t: model()[1](t).half().cpu()
    def build(name, key, make):
        if "pre" not in M: M["pre"] = re.sub(r" at 0x[0-9a-fA-F]+", "", repr(model()[2]))                         # exact preprocessing pipeline
        s = C.sig([C.backbone_id(a.backbone), M["pre"], ENC_SRC, key])
        if os.path.exists(f"{out}/{name}.pt") and os.path.exists(f"{out}/{name}.sig") and open(f"{out}/{name}.sig").read().strip() == s:
            print("up to date", name, flush=True); return
        torch.save(make(), f"{out}/{name}.pt"); open(f"{out}/{name}.sig", "w").write(s); print("cached", name, flush=True)
    size = lambda p: (os.stat(p).st_size, os.stat(p).st_mtime_ns) if os.path.exists(p) else -1

    sets = {"fairface_train": lambda: C.fairface("train"), "fairface_val": lambda: C.fairface("val")}
    if os.path.isdir(C.PATH["utk"]): sets["utkface"] = C.utkface
    else: print("NOT FOUND UTKFace at", C.PATH["utk"], "- cross-dataset UTKFace results will be reported as missing", flush=True)
    if os.path.isfile(f"{C.PATH['facet']}/annotations/annotations.csv"): sets["facet"] = C.facet
    else: print("NOT FOUND FACET at", C.PATH["facet"], "- cross-dataset FACET results will be reported as missing", flush=True)
    for name, fn in sets.items():
        rows = fn()
        def make(rows=rows):
            lab = torch.tensor([r[2:] for r in rows])
            return {"emb": images([(r[0], r[1]) for r in rows]), "gender": lab[:, 0], "age9": lab[:, 1], "age": lab[:, 2], "race": lab[:, 3]}
        build(name, [(r[0], size(r[0])) + tuple(r[1:]) for r in rows], make)
    pairs = lambda name, fn: (lambda imgs, caps, c2i: build(name, [[(p, size(p)) for p in imgs], caps, c2i],
        lambda: {"img": images([(p, None) for p in imgs]), "txt": texts(caps), "cap2img": c2i}))(*fn())
    pairs("flickr_train", lambda: C.flickr("train")); pairs("flickr_test", lambda: C.flickr("test"))
    classes, temps = C.imagenet_classes_templates()
    def inv():
        from imagenetv2_pytorch import ImageNetV2Dataset
        enc_img, _, pre = model(); E, Y = [], []
        for x, y in DataLoader(ImageNetV2Dataset(transform=pre, location=C.PATH["imnv2"]), batch_size=bs, num_workers=8):
            E.append(enc_img(x).half().cpu()); Y.append(y)
        W = texts([t.format(c) for c in classes for t in temps]).view(len(classes), len(temps), -1)
        return {"emb": torch.cat(E), "y": torch.cat(Y), "cls_txt": W}
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(C.PATH["imnv2"]) for f in fs)
    build("imagenetv2", [[(p, size(p)) for p in files], classes, temps], inv)
    T = {"eval_probes": C.EVAL_PROBES, "eval_queries": C.EVAL_QUERIES, "zhang_prompts": C.zhang_prompts(),
         "train_probes": C.TRAIN_PROBES, "train_queries": C.TRAIN_QUERIES, **{f"acc_{k}": v for k, v in C.ACC_PROMPTS.items()}}
    build("texts", T, lambda: {k: texts(v) for k, v in T.items()})
    for need in (f"{C.PATH['coco']}/annotations/captions_train2017.json", f"{C.PATH['coco']}/annotations/captions_val2017.json"):
        if not os.path.exists(need): raise SystemExit(f"NOT FOUND {need}: everything else is cached; add COCO Captions 2017 and run again")
    pairs("coco_train", lambda: C.coco("train")); pairs("coco_test", lambda: C.coco("val"))

if __name__ == "__main__":
    C.check_disjoint(); main()
