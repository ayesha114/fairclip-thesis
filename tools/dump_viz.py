"""Export 2,000 FairFace validation embeddings (CLIP and FairCLIP-U, 50 principal components) for t-SNE and the probes."""
import os, sys, torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fairclip")); import common as C
out=f"{C.PATH['results']}/viz"; os.makedirs(out,exist_ok=True)
for name in ["ViT-B/32","ViT-B/16","ViT-L/14","ViT-H/14"]:
    bb=C.bbs(name); d=torch.load(f"{C.PATH['cache']}/{bb}/fairface_val.pt")
    idx=np.random.RandomState(0).choice(len(d["emb"]),2000,replace=False); X0=C.nrm(d["emb"][idx].float()); res={}
    for at in ("gender","age","race"):
        p=f"{C.PATH['ckpt']}/{bb}/sens-k128_{at}_s42.pt"
        if not os.path.exists(p): print("missing",p); continue
        ck=torch.load(p,map_location="cpu"); A=C.Adapter(X0.shape[1]); A.load_state_dict(ck["img"])
        with torch.no_grad(): X1=C.proj(A(X0),ck["B"])
        X=torch.cat([X0,X1]); X=X-X.mean(0); Vt=torch.linalg.svd(X,full_matrices=False)[2]
        res[at+"_pca50"]=(X@Vt[:50].T).numpy().astype(np.float32); res[at+"_group"]=d[at][idx].numpy()
    np.savez_compressed(f"{out}/tsne_{bb}.npz",**res); print("saved",bb)
