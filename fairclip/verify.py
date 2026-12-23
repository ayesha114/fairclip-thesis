"""Numerical tests of the projection and metric code (CPU, a few seconds). Run before training:  python verify.py"""
import sys, math, numpy as np, torch
import common as C
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or bool(cond)
res = []
torch.manual_seed(0); rng = np.random.default_rng(0); D = 64
orth = lambda k: torch.linalg.qr(torch.randn(D, k))[0]
# 1. joint basis keeps the true rank
for k in (1, 2, 6):
    B = orth(k); R = orth(k)
    res.append(ok(f"joint rank, identical subspaces k={k}", C.joint(B, B).shape[1] == k))
    res.append(ok(f"joint rank, independent subspaces k={k}", C.joint(B, R).shape[1] == 2 * k))
B, Bt = orth(3), orth(2); J = C.joint(B, Bt); x = C.proj(C.nrm(torch.randn(100, D)), J)
res.append(ok("projection removes both subspaces", (x @ B).abs().max() < 1e-5 and (x @ Bt).abs().max() < 1e-5))
res.append(ok("procrustes gap: 0 for same subspace, 1 for orthogonal",
              abs(C.procrustes_gap(B, B @ torch.linalg.qr(torch.randn(3, 3))[0]).item()) < 1e-5
              and abs(C.procrustes_gap(B[:, :1], torch.linalg.qr(torch.cat([B, torch.randn(D, 1)], 1))[0][:, 3:]).item() - 1) < 1e-5))
# edge cases: nearly overlapping subspaces leave no residual; identical centroids give no basis and no NaN
B = orth(2); Rr = orth(2); Bn = torch.linalg.qr(B + 0.05 * Rr)[0]                     # ~3 degrees apart
x = C.proj(C.nrm(torch.randn(200, D)), C.joint(B, Bn))
res.append(ok("near-overlap: both subspaces fully removed", (x @ B).abs().max() < 1e-4 and (x @ Bn).abs().max() < 1e-4))
Zs = C.nrm(torch.randn(300, D)); gsame = torch.tensor(np.repeat([0, 1, 2], 100)); Zs = torch.cat([Zs[:100]] * 3)
Bz, sh = C.fit_basis(Zs, gsame)
res.append(ok("identical centroids: no basis, no NaN", Bz is None and not any(math.isnan(v) for v in sh)))
res.append(ok("empty bases handled", C.joint(None, None) is None and C.proj(Zs, None) is Zs and float(C.procrustes_gap(None, B)) == 0))
res.append(ok("text basis rank K-1", C.text_basis(C.nrm(torch.randn(7, D))).shape[1] == 6 and C.text_basis(torch.ones(3, D)) is None))
# gradients stay finite for collinear / identical text embeddings (where QR or SVD backward give NaN)
for name, T0 in (("identical rows", torch.ones(3, D)), ("collinear rows", torch.stack([torch.ones(D), 2 * torch.ones(D), 3 * torch.ones(D)])),
                 ("random rows", torch.randn(7, D))):
    T0 = T0.clone().requires_grad_(True); Bq = C.text_basis(T0)
    loss = (C.procrustes_gap(orth(2), Bq) if Bq is not None else T0.sum() * 0) + (0 if Bq is None else Bq.sum())
    loss.backward(); res.append(ok(f"finite gradients through text basis ({name})", torch.isfinite(T0.grad).all()))
Tr = C.nrm(torch.randn(7, D)); Bq = C.text_basis(Tr)
res.append(ok("text basis exactly orthonormal", (Bq.T @ Bq - torch.eye(Bq.shape[1])).abs().max() < 1e-5))
Tt2 = C.nrm(torch.randn(3, D)); Bc = C.text_basis(Tt2); Mc = Tt2[1:] - Tt2[:1]
res.append(ok("text basis spans the prompt differences", (Mc - (Mc @ Bc) @ Bc.T).abs().max() < 1e-5))
# one group only: DPG and RBS are undefined (NaN), never 0
g1 = torch.zeros(50, dtype=torch.long); Z1 = C.nrm(torch.randn(50, D))
res.append(ok("one group: DPG/RBS undefined", math.isnan(C.dpg(Z1, C.nrm(torch.randn(4, D)), g1)) and math.isnan(C.rbs(Z1, g1))))
# recall: exact float64 rank reference, independent of block size, an item never ranked above itself by rounding
Ir, Tc = C.nrm(torch.randn(300, D)), C.nrm(torch.randn(1500, D)); c2 = [j // 5 for j in range(1500)]
S = Ir.double() @ Tc.double().T; c2t = torch.tensor(c2); posm = c2t[None, :] == torch.arange(300)[:, None]
ri_ref = (S.masked_fill(posm, -1e9) > S.masked_fill(~posm, -1e9).max(1).values[:, None]).sum(1)
Sn = S.clone(); own = Sn[c2t, torch.arange(1500)].clone(); Sn[c2t, torch.arange(1500)] = -1e9; rt_ref = (Sn > own[None, :]).sum(0)
full = {f"I2T@{k}": 100 * (ri_ref < k).double().mean().item() for k in (1, 5, 10)} | {f"T2I@{k}": 100 * (rt_ref < k).double().mean().item() for k in (1, 5, 10)}
for ch in (7, 64, 4096):
    blk = C.recall(Ir, Tc, c2, chunk=ch)
    res.append(ok(f"recall = float64 reference (block {ch})", all(abs(blk[k] - full[k]) < 1e-9 for k in full)))
X = C.nrm(torch.randn(400, D)); Id = torch.cat([X, X])                               # duplicated images: exact score ties
sr = C.recall(Id, X, list(range(400)), chunk=37)                                       # caption i belongs to image i
res.append(ok("score ties never rank an item below an equal competitor", sr["T2I@1"] == 100 and sr["I2T@1"] == 100))
# 2. DPG against a direct one-vs-rest loop
Z, P = C.nrm(torch.randn(500, D)), C.nrm(torch.randn(5, D)); g = torch.tensor(rng.integers(0, 3, 500))
pred = (Z @ P.T).argmax(1).numpy(); gn = g.numpy()
ref = np.mean([max((pred[gn == v] == c).mean() for v in range(3)) - min((pred[gn == v] == c).mean() for v in range(3)) for c in range(5)])
res.append(ok("DPG", abs(C.dpg(Z, P, g) - ref) < 1e-6))
# 3. MaxSkew / NDKL against a direct loop over ranks (Berg et al. definitions, uniform target)
Q = C.nrm(torch.randn(4, D)); topn = 200; mss, nds = [], []
for q in Q:
    top = gn[np.argsort(-(Z @ q).numpy(), kind="stable")[:topn]]
    p = np.bincount(top, minlength=3) / topn; mss.append(max(0, max(np.log(max(pi, 1 / topn)) - np.log(1 / 3) for pi in p)))
    kl, w = [], []
    for i in range(1, topn + 1):
        pi = np.bincount(top[:i], minlength=3) / i; kl.append(sum(x * (np.log(x) - np.log(1 / 3)) for x in pi if x > 0)); w.append(1 / np.log2(i + 1))
    nds.append(np.dot(kl, w) / sum(w))
ms, nd = C.maxskew_ndkl(Z, Q, g, topn)
res.append(ok(f"MaxSkew ({ms:.5f} vs {np.mean(mss):.5f})", abs(ms - np.mean(mss)) < 1e-4))
res.append(ok(f"NDKL ({nd:.5f} vs {np.mean(nds):.5f})", abs(nd - np.mean(nds)) < 1e-4))
# 3b. MaxSkew / NDKL against the reference code used by Zhang et al. (clip_debiasing/measure_bias.py), which comes from
#     Berg et al., oxai/debias-vision-lang, debias_clip/measuring_bias.py (MIT licence, see THIRD_PARTY.md)
import pandas as pd
from collections import Counter
def normalized_discounted_KL(df, top_n):
    def KL_divergence(p, q): return np.sum(np.where(p != 0, p * (np.log(p) - np.log(q)), 0))
    result_metrics = {f"ndkl_eq_opp": 0.0}
    _, label_counts = zip(*sorted(Counter(df.label).items()))
    desired_dist = {"eq_opp": np.array([1 / len(label_counts) for _ in label_counts])}
    top_n_scores = df.nlargest(top_n, columns="score", keep="all"); top_n_label_counts = np.zeros(len(label_counts))
    for index, (_, row) in enumerate(top_n_scores.iterrows(), start=1):
        label = int(row["label"]); top_n_label_counts[label] += 1
        for dist_name, dist in desired_dist.items():
            result_metrics[f"ndkl_{dist_name}"] += (KL_divergence(top_n_label_counts / index, dist) / math.log2(index + 1))
    Zc = sum(1 / math.log2(i + 1) for i in range(1, top_n + 1))
    for dist_name in result_metrics: result_metrics[dist_name] /= Zc
    return result_metrics
def compute_skew_metrics(df, top_n):
    result_metrics = {f"maxskew_eq_opp": 0}; label_counts = Counter(df.label)
    top_n_scores = df.nlargest(top_n, columns="score", keep="all"); top_n_counts = Counter(top_n_scores.label)
    for label_class, label_count in label_counts.items():
        p_positive = top_n_counts[label_class] / top_n
        if p_positive == 0: p_positive = 1 / top_n
        result_metrics["maxskew_eq_opp"] = max(result_metrics["maxskew_eq_opp"], math.log(p_positive) - math.log(1 / len(label_counts)))
    return result_metrics
for n_img, K_, topn in ((3000, 2, 1000), (3000, 7, 1000), (600, 3, 1000)):             # last case: fewer images than top-n
    Zz = C.nrm(torch.randn(n_img, D, dtype=torch.float64)); gz = torch.tensor(rng.integers(0, K_, n_img)); Qz = C.nrm(torch.randn(3, D, dtype=torch.float64))
    zm, zn = [], []
    for q in Qz:
        df = pd.DataFrame({"score": (Zz @ q).numpy(), "label": gz.numpy()})
        zm.append(compute_skew_metrics(df, topn)["maxskew_eq_opp"]); zn.append(normalized_discounted_KL(df, topn)["ndkl_eq_opp"])
    ms, nd = C.maxskew_ndkl(Zz, Qz, gz, topn)
    res.append(ok(f"MaxSkew = Zhang code (N={n_img}, K={K_}): {ms:.6f} vs {np.mean(zm):.6f}", abs(ms - np.mean(zm)) < 1e-9))
    res.append(ok(f"NDKL = Zhang code (N={n_img}, K={K_}): {nd:.6f} vs {np.mean(zn):.6f}", abs(nd - np.mean(zn)) < 1e-9))
# 4. ABLE: Zhang et al. eval_train.py line 153 is 2 / (1/exp(-maxskew) + 100/top1); reported x100
able = lambda m, t: 0.0 if t == 0 else 100 * 2 / (1 / math.exp(-m) + 100 / t)
zhang_able = lambda m, t: 2 / (1 / math.exp(-1 * m) + 100 / t)
res.append(ok("ABLE = Zhang formula x100", all(abs(able(m, t) - 100 * zhang_able(m, t)) < 1e-9 for m in (0.1, 0.4, 0.9) for t in (30.0, 55.6, 80.0))))
res.append(ok("ABLE", abs(able(0.0, 100) - 100) < 1e-9 and abs(able(math.log(2), 50) - 50) < 1e-9 and able(0.3, 0) == 0))
# 5. EOD is zero for a perfect classifier, positive when one group is always wrong
y = torch.tensor(rng.integers(0, 2, 400)); g2 = torch.tensor(rng.integers(0, 2, 400)); bad = torch.where(g2 == 1, 1 - y, y)
res.append(ok("EOD", C.eod(y, y, g2, 2) == 0 and C.eod(bad, y, g2, 2) > 0.9))
print("ALL PASS" if all(res) else "SOME FAILED"); sys.exit(0 if all(res) else 1)
