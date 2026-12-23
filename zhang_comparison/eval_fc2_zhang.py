"""FairCLIP checkpoints (keep=8 'fairclip' and the sens-k* runs) + plain CLIP, evaluated with Zhang's own run_eval."""
import os, sys, json, math, glob, argparse, torch, clip
if "FAIRCLIP_DIR" not in os.environ: sys.exit("STOP: run  source scripts/env.sh  first")
sys.path.insert(0, os.path.expanduser(os.environ["FAIRCLIP_DIR"])); import common as C
from eval_all import run_eval

def main():
    need = ["FAIRCLIP_DIR", "ZH_FACET", "ZH_UTK", "ZH_FLICKR_JSON"]; miss = [v for v in need if not os.environ.get(v)]
    if miss: sys.exit(f"STOP: set the same env vars you used for eval_fs.py: {miss}")
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); a = ap.parse_args()
    FD = os.environ["ZH_FACET"]
    dev = "cuda"; BB = a.backbone; BBS = BB.replace("/", "_"); os.makedirs("results", exist_ok=True)
    OUT = f"results/FC2_ZHANGEVAL_{BBS}.jsonl"
    done = {(j["attr"], j["method"], j["seed"]) for j in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    cm, PRE = clip.load(BB, device=dev); cm.eval(); D = cm.text_projection.shape[1]

    class M(torch.nn.Module):
        def __init__(s, ck=None):
            super().__init__(); s.ck = ck is not None
            if s.ck:
                s.Ai, s.At = C.Adapter(D).to(dev), C.Adapter(D).to(dev); s.Ai.load_state_dict(ck["img"]); s.At.load_state_dict(ck["txt"])
                s.B = None if ck["B"] is None else ck["B"].to(dev); s.Bx = None if ck["Bx"] is None else ck["Bx"].to(dev)
        @torch.no_grad()
        def encode_image(s, x):
            e = C.nrm(cm.encode_image(x.to(dev)).float()); return C.proj(s.Ai(e), s.B) if s.ck else e
        @torch.no_grad()
        def encode_text(s, t):
            e = C.nrm(cm.encode_text(t.to(dev)).float()); return C.proj(s.At(e), s.Bx) if s.ck else e

    def run(at, method, seed, ck):
        if (at, method, seed) in done: print("SKIP", at, method, seed, flush=True); return
        os.environ["ZH_FACET"] = FD if at != "race" else "/none"   # FACET has no race label (same rule as eval_zhang_facet.py)
        ff, facet, (t1, t5), ret = run_eval(M(ck).eval(), PRE, attribute=at)
        ms = float(ff["maxskew"]["eq_opp"]); nd = float(ff["ndkl"]["eq_opp"])
        row = dict(backbone=BB, attr=at, method=method, seed=seed, MaxSkew=ms, NDKL=nd,
                   ABLE=100 * 2 / (1 / math.exp(-ms) + 100 / float(t1)), INv2_top1=float(t1), INv2_top5=float(t5),
                   TR5=ret["txt_r5"] if ret else None, IR5=ret["img_r5"] if ret else None,
                   FACET_MaxSkew=float(facet["maxskew"]["eq_opp"]) if facet else None,
                   FACET_NDKL=float(facet["ndkl"]["eq_opp"]) if facet else None)
        open(OUT, "a").write(json.dumps(row) + "\n"); print("DONE", row, flush=True); torch.cuda.empty_cache()

    for at in ("gender", "age", "race"):
        run(at, "clip", "-", None)
        for tag in ("fairclip", "sens-k32", "sens-k64", "sens-k128"):
            for p in sorted(glob.glob(f"{C.PATH['ckpt']}/{BBS}/{tag}_{at}_s*.pt")):
                run(at, tag, p.rsplit("_s", 1)[1][:-3], torch.load(p, map_location=dev))
    print("FC2_ZHANGEVAL_DONE", BB, flush=True)

if __name__ == "__main__":
    main()
