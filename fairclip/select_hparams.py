"""Choose ONE setting (fair, keep, task) for all backbones/attributes using held-out TRAIN data only (ViT-B/32, seed 42).
Rule: lowest mean fairness ratio among settings whose worst held-out R@5 drop and task-accuracy drop are both <= 2;
otherwise the setting with the smallest worst drop (reported as FALLBACK). train.py reuses a grid run only if unchanged."""
import os, json, subprocess, itertools, torch
import common as C
SEL = C.PATH["ckpt"] + "_select"; env = dict(os.environ, CKPT_DIR=SEL)
GRID = list(itertools.product([0.1, 0.25, 0.5], [8.0, 32.0], [1.0, 5.0])); res = {}
for f, k, t in GRID:
    tag = f"sel_f{f}_k{k}_t{t}"; scores = []
    for attr in ("gender", "age", "race"):
        subprocess.run(["python", "train.py", "--backbone", "ViT-B/32", "--attr", attr, "--fair", str(f), "--keep", str(k),
                        "--task", str(t), "--tag", tag], check=True, env=env)
        h = torch.load(f"{SEL}/ViT-B_32/{tag}_{attr}_s42.pt", map_location="cpu")["heldout"]; c, z = h["clip"], h["fairclip"]
        ratio = sum(z[m] / max(c[m], 1e-8) for m in ("DPG", "MaxSkew", "NDKL")) / 3
        scores.append((ratio, c["R5"] - z["R5"], c["TaskAcc"] - z["TaskAcc"]))
    res[(f, k, t)] = (sum(s[0] for s in scores) / 3, max(s[1] for s in scores), max(s[2] for s in scores))
    print(f"fair={f} keep={k} task={t}  fairness ratio={res[(f, k, t)][0]:.3f}  worst R@5 drop={res[(f, k, t)][1]:.2f}"
          f"  worst task-acc drop={res[(f, k, t)][2]:.2f}", flush=True)
ok = {kk: v for kk, v in res.items() if v[1] <= 2.0 and v[2] <= 2.0}
if ok: best, rule = min(ok, key=lambda kk: ok[kk][0]), "lowest fairness ratio with worst held-out R@5 drop <= 2 and task-accuracy drop <= 2"
else:
    best, rule = min(res, key=lambda kk: max(res[kk][1], res[kk][2])), "FALLBACK: no setting met both limits; chose the smallest worst drop"
    print("WARNING", rule, flush=True)
os.makedirs(C.PATH["results"], exist_ok=True)
json.dump({"fair": best[0], "keep": best[1], "task": best[2], "rule": rule, "fallback": not ok,
           "fairness_ratio": res[best][0], "worst_r5_drop": res[best][1], "worst_acc_drop": res[best][2],
           "table": {f"{kk}": v for kk, v in res.items()}}, open(f"{C.PATH['results']}/best.json", "w"), indent=1)
print("BEST", best, res[best], flush=True)
