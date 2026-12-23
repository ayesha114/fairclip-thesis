import multiprocessing as mp; mp.set_start_method("fork", force=True)
import glob, os, json, torch, clip, clip_debiasing
import torch.nn.functional as F
class Cos(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    @torch.no_grad()
    def encode_image(s, x): return F.normalize(s.m.encode_image(x.to("cuda")).float(), dim=-1)
    @torch.no_grad()
    def encode_text(s, t): return F.normalize(s.m.encode_text(t.to("cuda")).float(), dim=-1)
dev = torch.device("cuda"); os.makedirs("results_cos", exist_ok=True)
for d in sorted(glob.glob("exp_fs/FS_*_s*")):
    if not os.path.exists(f"{d}/DONE"): continue
    name = os.path.basename(d); out = f"results_cos/{name}.json"
    if os.path.exists(out): print("SKIP", name); continue
    p = name.split("_"); bb = f"{p[1]}/{p[2]}"; at = p[3]
    if bb == "ViT-H/14":
        from clip_debiasing.models.model_vl_debiasing_h_14 import DebiasedCLIP; arch = ("ViT-H-14", "laion2b_s32b_b79k")
    else:
        from clip_debiasing.models.model_vl_debiasing import DebiasedCLIP; arch = bb
    m = DebiasedCLIP(arch, device=dev, mlp1_hidden_size=512, mlp2_hidden_size=1024, alpha=0.3).to(dev)
    m.load_state_dict(torch.load(f"{d}/best.pth", map_location=dev)); m.eval()
    ff = clip_debiasing.measure_bias(Cos(m).eval(), m.preprocess, clip.tokenize, attribute=at, dataset="fairface")
    fa = clip_debiasing.measure_bias(Cos(m).eval(), m.preprocess, clip.tokenize, attribute=at, dataset="facet") if os.path.isdir(os.environ.get("ZH_FACET", "")) else None
    j = {"name": name, "fairface": ff, "facet": fa}; json.dump(j, open(out, "w"), indent=1, default=float)
    print(name, "MaxSkew", round(float(ff["maxskew"]["eq_opp"]), 3), "NDKL", round(float(ff["ndkl"]["eq_opp"]), 3), flush=True)
    del m; torch.cuda.empty_cache()
