"""Prompt routing: group naming prompts are routed, no neutral or evaluation prompt is.  python tests/test_routing.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fairclip"))
import common as C
from routing import LEXICON, SET_A, SET_B, names_group
OCC = "doctor nurse engineer teacher CEO secretary pilot chef scientist lawyer".split()
NEUTRAL = OCC + ["criminal", "thief", "police officer", "housekeeper", "programmer", "dancer", "firefighter", "receptionist", "farmer", "librarian"]
assert len(LEXICON) == 48
assert all(names_group(f"a photo of a {w}") for w in SET_A) and all(names_group(f"a portrait of a {w}") for w in SET_B)
assert all(names_group(f"a photo of a {g} {o}") for g in ("female", "male") for o in OCC)
assert not any(names_group(f"a photo of a {w}") for w in NEUTRAL)
assert not any(names_group(p) for p in C.EVAL_PROBES + C.EVAL_QUERIES + C.zhang_prompts())
print("ROUTING TEST PASSED")
