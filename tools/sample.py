"""Usage: sample.py <run tag>  -> samples from the float, int8 pow2 PTQ and QAT int8 weights (seed 0, T=1)."""
import sys, random, torch
from train import *
tag = sys.argv[1]; ck = torch.load(D.parent / "runs" / f"{tag}.pt"); m = LM(ck["cfg"], ck["ctx"], ck["tied"])
for name, key, sch in (("float", "float", None), ("int8 pow2 PTQ", "float", "int8_pow2"), ("QAT int8 pow2", "qat_int8_pow2", "int8_pow2")):
    if key not in ck: continue
    m.load_state_dict(ck[key]); print(f"**{name}**:", ", ".join(sample(m, ck["ctx"], 20, random.Random(0), qparams(m, sch) if sch else None)), "\n")
