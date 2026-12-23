"""Compare methods in results/metrics_<backbone>.csv: mean over backbones and seeds (FairFace validation; utility sets).
Example:  python tools/compare.py --results results/fairclip --methods clip posthoc fairclip sens-k128
clip = pretrained CLIP, posthoc = FairCLIP-P, fairclip = FairCLIP-F, sens-k128 = FairCLIP-U, no-fair = lambda_F 0."""
import argparse, csv, glob, os, statistics as st
ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--methods", nargs="+", required=True)
ap.add_argument("--dataset", default="fairface_val", choices=["fairface_val", "utkface", "facet"]); a = ap.parse_args()
M = [("DPG", 0, 4), ("MaxSkewZ", 0, 3), ("NDKLZ", 0, 3), ("TaskAcc", 0, 3), ("ABLE", 0, 1), ("INv2_top1", 1, 1), ("Flickr_T2I@5", 1, 1)]
V, B = {}, []
for p in sorted(glob.glob(f"{a.results}/metrics_*.csv")):
    bb = os.path.basename(p)[8:-4]; B.append(bb)
    for r in csv.DictReader(open(p)):
        for k, util, _ in M:
            if r["dataset"] == ("utility" if util else a.dataset) and r.get(k):
                try: V.setdefault((k, r["attr"], r["method"], bb), []).append(float(r[k]))
                except ValueError: pass                                  # "NA: reason"
if not B: raise SystemExit(f"no metrics_*.csv in {a.results}")
print("backbones:", ", ".join(B)); print(f"{'metric':14s}{'attr':8s}" + "".join(f"{m:>12s}" for m in a.methods))
for k, _, nd in M:
    for at in ("gender", "age", "race", "mean"):
        cells = []
        for m in a.methods:
            x = [st.mean(V[(k, t, m, b)]) for t in (("gender", "age", "race") if at == "mean" else (at,)) for b in B if (k, t, m, b) in V]
            cells.append(f"{st.mean(x):12.{nd}f}" if x else f"{'-':>12s}")
        if any(c.strip() != "-" for c in cells): print(f"{k:14s}{at:8s}" + "".join(cells))
