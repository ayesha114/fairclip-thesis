import os, json, glob, torch
from eval_all import run_eval
def main():
    dev = torch.device("cuda"); os.makedirs("results", exist_ok=True)
    for d in sorted(glob.glob("exp_fs/FS_*_s*")):
        if not os.path.exists(f"{d}/DONE"): continue
        name = os.path.basename(d); out = f"results/{name}.json"
        if os.path.exists(out): print("SKIP", name); continue
        p = name.split("_"); bb = f"{p[1]}/{p[2]}"; at = p[3]
        if bb == "ViT-H/14":
            from clip_debiasing.models.model_vl_debiasing_h_14 import DebiasedCLIP; arch = ("ViT-H-14", "laion2b_s32b_b79k")
        else:
            from clip_debiasing.models.model_vl_debiasing import DebiasedCLIP; arch = bb
        model = DebiasedCLIP(arch, device=dev, mlp1_hidden_size=512, mlp2_hidden_size=1024, alpha=0.3).to(dev)
        model.load_state_dict(torch.load(f"{d}/best.pth", map_location=dev))
        ff, facet, (t1, t5), ret = run_eval(model, model.preprocess, attribute=at)
        j = {"name": name, "fairface": ff, "imagenetv2_top1": t1, "imagenetv2_top5": t5, "flickr": ret}
        json.dump(j, open(out, "w"), indent=1, default=float)
        print("SAVED", json.dumps(j, default=float), flush=True)
        del model; torch.cuda.empty_cache()
if __name__ == "__main__":
    main()
