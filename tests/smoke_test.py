"""End-to-end check without any dataset: random embeddings with a planted group direction go through
train.py, evaluate.py, eval_balanced.py and tools/compare.py. Runs on a GPU, or on the CPU (a patched temporary copy).
The numbers mean nothing; the test only shows that the pipeline runs and that the planted bias is removed.
Usage:  python tests/smoke_test.py"""
import csv, glob, os, shutil, subprocess, sys, tempfile, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="fairclip_smoke_"); code = f"{tmp}/fairclip"; shutil.copytree(f"{ROOT}/fairclip", code)
if not torch.cuda.is_available():
    for p in glob.glob(f"{code}/*.py"):
        s = open(p).read().replace('dev = "cuda"', 'dev = "cpu"').replace("torch.cuda.synchronize()", "None")
        s = s.replace("torch.cuda.reset_peak_memory_stats()", "None").replace("torch.cuda.max_memory_allocated()", "0")
        s = s.replace("torch.cuda.get_rng_state()", "torch.get_rng_state()"); open(p, "w").write(s)
sys.path.insert(0, code); import common as C
D, bb = 64, "ViT-B_32"; torch.manual_seed(0); cache = f"{tmp}/cache/{bb}"; os.makedirs(cache)
G = {a: torch.randn(k, D) for a, k in C.K.items()}                                   # one random direction per group
def faces(n):
    y = {a: torch.randint(k, (n,)) for a, k in C.K.items()}
    return {"emb": (torch.randn(n, D) + sum(0.8 * G[a][y[a]] for a in y)).half(), "age9": y["age"], **y}
def pairs(n):
    x = torch.randn(n, D); return {"img": x.half(), "txt": (x.repeat_interleave(2, 0) + 0.5 * torch.randn(2 * n, D)).half(),
                                   "cap2img": [i // 2 for i in range(2 * n)]}
cls = torch.randn(20, D); y = torch.randint(20, (400,))
data = {"fairface_train": faces(12000), "fairface_val": faces(3000), "utkface": faces(1500),
        "flickr_train": pairs(1500), "coco_train": pairs(1500), "flickr_test": pairs(300), "coco_test": pairs(300),
        "imagenetv2": {"emb": (cls[y] + 0.5 * torch.randn(400, D)).half(), "y": y, "cls_txt": (cls[:, None] + 0.1 * torch.randn(20, 3, D)).half()},
        "texts": {**{k: torch.randn(n, D).half() for k, n in (("eval_probes", 28), ("eval_queries", 8), ("zhang_prompts", 20), ("train_probes", 44), ("train_queries", 8))},
                  **{f"acc_{a}": G[a].half() for a in G}}}
for n, d in data.items(): torch.save(d, f"{cache}/{n}.pt"); open(f"{cache}/{n}.sig", "w").write("smoke")
env = dict(os.environ, CACHE_DIR=f"{tmp}/cache", CKPT_DIR=f"{tmp}/ckpt", RESULTS_DIR=f"{tmp}/results"); os.makedirs(f"{tmp}/results")
def run(*c):
    r = subprocess.run([sys.executable, *c], cwd=code, env=env, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:]); sys.exit(f"SMOKE TEST FAILED: {c[0]}")
    return r.stdout
for at in C.K:
    for tag, extra in (("fairclip", []), ("no-fair", ["--fair", "0"]), ("no-txtdeb", ["--no", "txtdeb"])):
        run("train.py", "--backbone", "ViT-B/32", "--attr", at, "--epochs", "2", "--fair", "0.5", "--keep", "8", "--tag", tag, *extra)
run("evaluate.py", "--backbone", "ViT-B/32"); run("eval_balanced.py", "--backbone", "ViT-B/32")
rows = list(csv.DictReader(open(f"{tmp}/results/metrics_{bb}.csv")))
assert not [r for r in rows if r["errors"]], "evaluation errors"
get = lambda m, a, k: float(next(r[k] for r in rows if (r["dataset"], r["attr"], r["method"]) == ("fairface_val", a, m)))
for a in C.K: assert get("fairclip", a, "RBS") < 0.2 * get("clip", a, "RBS"), f"planted {a} bias not removed"
print(run(f"{ROOT}/tools/compare.py", "--results", f"{tmp}/results", "--methods", "clip", "posthoc", "no-fair", "fairclip"))
shutil.rmtree(tmp); print("SMOKE TEST PASSED")
