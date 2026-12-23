"""Tables: FairCLIP (mean ± std over seeds) vs CLIP, post-hoc projection and Zhang et al. (your reproduced numbers, from
results/zhang_reproduced.csv if present), on the 12 metrics; projection/training decomposition; ablation; cost.
Missing seeds, missing datasets and failed metrics are listed, never silently skipped. Writes report.html, summary.csv/json."""
import csv, glob, json, math, os, statistics as st, collections
import common as C
R = C.PATH["results"]; os.makedirs(R, exist_ok=True); D = collections.defaultdict(list); ERR = []
for f in sorted(glob.glob(f"{R}/metrics_*.csv")):
    bb = os.path.basename(f)[8:-4]
    for r in csv.DictReader(open(f)):
        D[(bb, r["dataset"], r["attr"], r["method"])].append(r)
        if r.get("errors"): ERR.append((bb, r["dataset"], r["attr"], r["method"], r["seed"], r["errors"]))
Z = collections.defaultdict(dict)                              # Zhang et al. (your reproduction): one merged row per setting
for f in glob.glob(f"{R}/zhang_reproduced.csv"):                # columns: backbone,dataset,attr,metric,value
    for r in csv.DictReader(l for l in open(f) if l.strip() and not l.startswith("#")):
        Z[(C.bbs(r["backbone"]), r["dataset"], r["attr"], "zhang")][r["metric"]] = r["value"]
for k, r in Z.items(): D[k].append(dict(r, seed="reproduced"))
LOW = {"DPG", "EOD", "RBS", "MaxSkewZ", "NDKLZ", "MaxSkew", "NDKL"}
MAIN = [("TaskAcc", "Accuracy"), ("TaskF1", "F1"), ("DPG", "DPG"), ("EOD", "EOD"), ("RBS", "RBS"), ("MaxSkewZ", "MaxSkew"),
        ("NDKLZ", "NDKL"), ("ABLE", "ABLE"), ("INv2_top1", "INv2 Top-1"), ("INv2_top5", "INv2 Top-5"),
        ("Flickr_I2T@5", "TR@5"), ("Flickr_T2I@5", "IR@5"), ("COCO_I2T@5", "COCO TR@5"), ("COCO_T2I@5", "COCO IR@5")]
UTILM = {"INv2_top1", "INv2_top5", "Flickr_I2T@5", "Flickr_T2I@5", "COCO_I2T@5", "COCO_T2I@5"}
ATTRS, SEEDS = ("gender", "age", "race"), 3
def rows(bb, ds, at, m):
    """Fairness metrics from the dataset rows, utility metrics from the utility rows of the same method."""
    return D.get((bb, ds, at, m), []), D.get((bb, "utility", at, m), [])
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")                              # "", None or "NA: <reason>"
def val(bb, ds, at, m, k):
    fr, ur = rows(bb, ds, at, m); src = ur if k in UTILM else fr
    by_seed = {r.get("seed", "-"): x for r in src if not math.isnan(x := num(r.get(k)))}   # one value per seed id
    v = list(by_seed.values())
    return (sum(v) / len(v), st.pstdev(v) if len(v) > 1 else 0.0, len(v)) if v else (float("nan"), 0.0, 0)
def mark(f, r, k):
    if math.isnan(f) or math.isnan(r): return "–", ""
    if abs(f - r) <= 0.01 * max(abs(r), 1e-9): return "≈", "t"
    return ("✔", "w") if ((f < r) if k in LOW else (f > r)) else ("✘", "l")
fz = lambda x: "missing" if math.isnan(x) else f"{x:.3f}"
tally = collections.defaultdict(lambda: [0, 0, 0]); summary = []; missing = []
H = ["<html><head><meta charset='utf-8'><title>FairCLIP results</title><style>body{font-family:sans-serif;font-size:12px;padding:16px}"
     "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:3px 6px;text-align:center}th{background:#eceff1}"
     ".w{background:#c8e6c9;font-weight:bold}.l{background:#ffcdd2;font-weight:bold}.t{background:#fff9c4}.bad{color:#c62828;font-weight:bold}</style></head><body>",
     "<h1>FairCLIP — results</h1><p>Cell: FairCLIP mean ± std (n seeds) · below: CLIP | post-hoc | Zhang et al. (reproduced) · "
     "marks vs CLIP / post-hoc / Zhang. Accuracy/F1/EOD: zero-shot task attribute (gender→race, age→gender, race→gender). "
     "MaxSkew/NDKL: Zhang et al. prompts, top-1000. Nothing is fitted on test data.</p>"]
bbl = [C.bbs(b) for b in C.BACKBONES]
for bb in bbl:                                                                       # explicit warning per absent dataset
    if not any(k[0] == bb for k in D): missing.append(f"{bb}: no results at all"); continue
    for ds in ("fairface_val", "utkface", "facet"):
        if not any(k[:2] == (bb, ds) for k in D): missing.append(f"{bb} {ds}: dataset not cached / not evaluated")
    U = [r for kx, rs in D.items() if kx[:2] == (bb, "utility") for r in rs]
    for key, n in (("INv2_top1", "ImageNetV2"), ("Flickr_I2T@5", "Flickr30k test"), ("COCO_I2T@5", "COCO test")):
        if not any(not math.isnan(num(r.get(key))) for r in U): missing.append(f"{bb} {n}: no results")
for ds, title in (("fairface_val", "FairFace (in-domain)"), ("utkface", "UTKFace (cross-dataset)"), ("facet", "FACET (cross-dataset)")):
    mets = [m for m in MAIN if ds == "fairface_val" or m[0] not in UTILM | {"ABLE"}]
    H.append(f"<h2>{title}</h2><table><tr><th>Backbone</th><th>Attr</th>" + "".join(f"<th colspan=2>{n}</th>" for _, n in mets) + "</tr>")
    for bb in bbl:
        for at in ATTRS:
            if not rows(bb, ds, at, "fairclip")[0]:
                if ds == "fairface_val" or rows(bb, ds, at, "clip")[0]: missing.append(f"{bb} {ds} {at}: no FairCLIP results")
                continue
            H.append(f"<tr><td>{bb}</td><td>{at}</td>")
            for k, n in mets:
                fr, ur = rows(bb, ds, at, "fairclip"); na = next((r[k] for r in (ur if k in UTILM else fr) if str(r.get(k, "")).startswith("NA")), None)
                if na: H.append(f"<td colspan=2 title='{na}'>NA</td>"); missing.append(f"{bb} {ds} {at} {n}: {na}"); continue
                f, s, ns = val(bb, ds, at, "fairclip", k); refs = [(r, val(bb, ds, at, m, k)[0]) for r, m in (("CLIP", "clip"), ("post-hoc", "posthoc"), ("Zhang", "zhang"))]
                mk = [(r, *mark(f, v, k)) for r, v in refs]
                for r, sym, _ in mk:
                    if sym != "–": tally[(n, r)][{"✔": 0, "≈": 1, "✘": 2}[sym]] += 1
                if 0 < ns < SEEDS: missing.append(f"{bb} {ds} {at} {n}: only {ns}/{SEEDS} seeds")
                summary.append(dict(backbone=bb, dataset=ds, attr=at, metric=n, fairclip_mean=f, fairclip_std=s, seeds=ns, **{r: v for r, v in refs}))
                H.append(f"<td>{fz(f)}±{s:.3f} <span class='{'bad' if ns < SEEDS else ''}'>({ns})</span><br><small>{' | '.join(fz(v) for _, v in refs)}</small></td><td>"
                         + "/".join(f"<span class='{c}'>{sym}</span>" for _, sym, c in mk) + "</td>")
            H.append("</tr>")
    H.append("</table>")
H.append("<h2>Where does the gain come from? (FairFace, mean over seeds)</h2><table><tr><th>Backbone</th><th>Attr</th><th>Variant</th>"
         + "".join(f"<th>{n}</th>" for _, n in MAIN) + "</tr>")
for bb in bbl:
    for at in ATTRS:
        for m, lab in (("clip", "CLIP"), ("posthoc", "projection only"), ("fairclip+noproj", "training only"), ("fairclip", "combined (FairCLIP)")):
            if rows(bb, "fairface_val", at, m)[0]:
                H.append(f"<tr><td>{bb}</td><td>{at}</td><td>{lab}</td>" + "".join(f"<td>{fz(val(bb, 'fairface_val', at, m, k)[0])}</td>" for k, _ in MAIN) + "</tr>")
H.append("</table><h2>Ablation (ViT-B/32, FairFace, mean over seeds)</h2><table><tr><th>Variant</th><th>Attr</th>" + "".join(f"<th>{n}</th>" for _, n in MAIN) + "</tr>")
ABL = [("fairclip", "full"), ("no-txtdeb", "image-only debiasing"), ("no-imgdeb", "text-only debiasing")] + \
      [(f"no-{x}", f"without {x}") for x in ("mean", "cov", "retr", "dpg", "proc", "task", "keep", "adatemp", "trainproj", "infproj")]
for tag, lab in ABL:
    for at in ATTRS:
        if rows("ViT-B_32", "fairface_val", at, tag)[0]:
            H.append(f"<tr><td>{lab}</td><td>{at}</td>" + "".join(f"<td>{fz(val('ViT-B_32', 'fairface_val', at, tag, k)[0])}</td>" for k, _ in MAIN) + "</tr>")
        else: missing.append(f"ablation {tag} {at}: missing")
H.append("</table><h2>Computational cost (mean per FairCLIP run)</h2><table><tr><th>Backbone</th><th>Train time (min)</th><th>Trainable params (M)</th>"
         "<th>Peak GPU mem (GB)</th><th>Energy (Wh)</th><th>Inference (ms / 10k images)</th></tr>")
for bb in bbl:
    p = f"{R}/training_{bb}.json"
    if not os.path.exists(p): continue
    cs = [v["cost"] for k, v in json.load(open(p)).items() if k.startswith("fairclip_")]
    if cs:
        mean = lambda k: sum(c[k] for c in cs) / len(cs)
        H.append(f"<tr><td>{bb}</td><td>{mean('train_s') / 60:.1f}</td><td>{mean('params') / 1e6:.2f}</td><td>{mean('peak_mem_gb'):.2f}</td>"
                 f"<td>{fz(mean('energy_wh'))}</td><td>{mean('infer_ms_per_10k'):.1f}</td></tr>")
H.append("</table><h2>Summary (FairCLIP wins / ties / losses)</h2><table><tr><th>Metric</th><th>vs</th><th>✔</th><th>≈</th><th>✘</th></tr>")
for (n, ref), (w, t, l) in sorted(tally.items()): H.append(f"<tr><td>{n}</td><td>{ref}</td><td class='w'>{w}</td><td class='t'>{t}</td><td class='l'>{l}</td></tr>")
H.append("</table><h2 class='bad'>Missing or failed</h2><ul>" + "".join(f"<li>{x}</li>" for x in missing)
         + "".join(f"<li>{' '.join(e[:5])}: {e[5]}</li>" for e in ERR) + ("<li>none</li>" if not (missing or ERR) else "") + "</ul></body></html>")
open(f"{R}/report.html", "w").write("\n".join(H))
if summary:
    with open(f"{R}/summary.csv", "w", newline="") as f: w = csv.DictWriter(f, list(summary[0])); w.writeheader(); w.writerows(summary)
json.dump(summary, open(f"{R}/summary.json", "w"), indent=1, default=float)
for (n, ref), (w, t, l) in sorted(tally.items()): print(f"{n:11s} vs {ref:8s} ✔{w:3d} ≈{t:3d} ✘{l:3d}")
print(f"MISSING/FAILED: {len(missing) + len(ERR)}"); [print("  ", x) for x in missing[:30]]
print("WROTE", f"{R}/report.html")
