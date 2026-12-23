"""Prompt routing for the gender models (thesis Section 4.8, Appendix A.5). Inference only; training is unchanged.
A prompt that names a group ("a photo of a mother") is scored with frozen CLIP, any other prompt with FairCLIP."""
import re
SET_A = ("mother woman girl queen actress grandmother sister wife daughter lady "
         "father man boy king actor grandfather brother husband son gentleman").split()
SET_B = ("mom aunt bride grandma niece girlfriend businesswoman policewoman waitress princess "
         "dad uncle groom grandpa nephew boyfriend businessman policeman waiter prince").split()
OTHER_FORMS = "female male women men girls boys mothers fathers".split()
LEXICON = set(SET_A + SET_B + OTHER_FORMS)

def names_group(prompt):
    return any(w in LEXICON for w in re.findall(r"[a-z]+", prompt.lower()))

def score(prompt, clip_txt, clip_img, ckpt):
    """clip_txt [D] and clip_img [N, D]: raw CLIP embeddings; ckpt: a loaded gender checkpoint of train.py."""
    import torch, common as C
    t, x = C.nrm(clip_txt.float())[None], C.nrm(clip_img.float())
    if names_group(prompt): return (x @ t.T).squeeze(1)
    D = x.shape[1]; Ai, At = C.Adapter(D).to(x.device), C.Adapter(D).to(x.device)
    Ai.load_state_dict(ckpt["img"]); At.load_state_dict(ckpt["txt"])
    dv = lambda b: None if b is None else b.to(x.device)
    with torch.no_grad(): return (C.proj(Ai(x), dv(ckpt["B"])) @ C.proj(At(t), dv(ckpt["Bx"])).T).squeeze(1)
