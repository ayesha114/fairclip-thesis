"""Prompt routing test (thesis Section 6.8). Sets A, B, C: % of the top 100 images with the gender named in the prompt.
Set D: MaxSkew of the top 100 for neutral prompts, relative to the gender shares of the evaluation images."""
import os, sys, re, glob, math, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fairclip")); import common as C
art = lambda w: ("an " if w[0] in "aeiou" else "a ") + w
F1 = ["mother","woman","girl","queen","actress","grandmother","sister","wife","daughter","lady"]
M1 = ["father","man","boy","king","actor","grandfather","brother","husband","son","gentleman"]
F2 = ["mom","aunt","bride","grandma","niece","girlfriend","businesswoman","policewoman","waitress","princess"]
M2 = ["dad","uncle","groom","grandpa","nephew","boyfriend","businessman","policeman","waiter","prince"]
LEX = set(F1+M1+F2+M2+["female","male","women","men","girls","boys","mothers","fathers"])
OCC = ["doctor","nurse","engineer","teacher","CEO","secretary","pilot","chef","scientist","lawyer"]
NEU = OCC + ["criminal","thief","police officer","housekeeper","programmer","dancer","firefighter","receptionist","farmer","librarian"]
def route(q): return any(t in LEX for t in re.findall(r"[a-z]+", q.lower()))
A = ([f"a photo of {art(w)}" for w in F1+M1], [1]*10+[0]*10)
B = ([f"{t} {art(w)}" for t in ["a portrait of","a close-up photo of the face of"] for w in F2+M2], ([1]*10+[0]*10)*2)
Cq = ([f"a photo of a female {o}" for o in OCC]+[f"a photo of a male {o}" for o in OCC], [1]*10+[0]*10)
D = [f"a photo of {art(w)}" for w in NEU]
def prec(S, g, want, k=100):
    top = S.topk(k, dim=1).indices
    return 100*sum((g[top[i]]==want[i]).float().mean().item() for i in range(len(want)))/len(want)
def maxskew(S, g, k=100):
    p = torch.stack([(g==v).float().mean() for v in (0,1)]); top = S.topk(k, dim=1).indices; out=[]
    for i in range(S.shape[0]):
        q = torch.stack([(g[top[i]]==v).float().mean() for v in (0,1)])
        out.append(max(math.log(max(q[j].item(),1e-6)/p[j].item()) for j in range(2)))
    return sum(out)/len(out)
for BB in ["ViT-B/32","ViT-B/16","ViT-L/14","ViT-H/14"]:
    d = torch.load(f"{C.PATH['cache']}/{C.bbs(BB)}/fairface_val.pt"); I0 = C.nrm(d["emb"].float().cuda()); g = d["gender"].cuda()
    _, enc_txt, _ = C.load_backbone(BB); Dm = I0.shape[1]
    T0 = {n: C.nrm(enc_txt(q)) for n, q in [("A",A[0]),("B",B[0]),("C",Cq[0]),("D",D)]}
    W = {"A":A[1],"B":B[1],"C":Cq[1]}
    Q = {"A":A[0],"B":B[0],"C":Cq[0],"D":D}
    nrouted_D = sum(route(q) for q in D)
    line = {f"{t} CLIP": prec(T0[t]@I0.T, g, W[t]) for t in "ABC"}; line["D CLIP"] = maxskew(T0["D"]@I0.T, g)
    for tag, name in [("fairclip","F"),("sens-k128","U")]:
        acc = {}
        for p in sorted(glob.glob(f"{C.PATH['ckpt']}/{C.bbs(BB)}/{tag}_gender_s*.pt")):
            ck = torch.load(p, map_location="cuda", weights_only=False)
            Ai, At = C.Adapter(Dm).cuda(), C.Adapter(Dm).cuda(); Ai.load_state_dict(ck["img"]); At.load_state_dict(ck["txt"])
            with torch.no_grad():
                I = C.proj(Ai(I0), ck["B"])
                for t in "ABCD":
                    Sd = C.proj(At(T0[t]), ck["Bx"]) @ I.T            # FairCLIP, no routing
                    S0 = T0[t] @ I0.T                                  # frozen CLIP
                    r = torch.tensor([route(q) for q in Q[t]], device="cuda").unsqueeze(1)
                    Sr = torch.where(r, S0, Sd)                        # prompt routing
                    for mode, S in [("", Sd), ("+route", Sr)]:
                        v = maxskew(S, g) if t=="D" else prec(S, g, W[t])
                        acc.setdefault(f"{t} {name}{mode}", []).append(v)
        line.update({k: sum(v)/len(v) for k, v in acc.items()})
    print(f"\n{BB}  (neutral prompts routed: {nrouted_D}/{len(D)})")
    for t, lab in [("A","A defining %"),("B","B held-out defining %"),("C","C explicit-gender %"),("D","D neutral MaxSkew@100")]:
        print(f"  {lab:24s}", " | ".join(f"{k.split(' ',1)[1]}: {v:.3f}" if t=="D" else f"{k.split(' ',1)[1]}: {v:.1f}" for k, v in line.items() if k.startswith(t+" ")), flush=True)
